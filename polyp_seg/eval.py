"""Probability caching, model inference (CNN/SAM/MedSAM/SAM 2), and candidate scoring."""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import torch

from .cnn import CnnPredictor
from .data import file_hash, load_pair, select
from .metrics import mask_metrics
from .postprocess import blend_probabilities, refine
from .sam import Sam2Adapter, SamAdapter, interior_point, interior_points, mask_box, mask_boxes


def save_prob(path: Path, probability: np.ndarray) -> None:
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as stream:
        tmp = Path(stream.name)
    try:
        np.savez_compressed(tmp, probability=probability.astype("float32"))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_prob(output: str | Path, name: str, split: str, sample_id: str) -> np.ndarray:
    key = hashlib.sha256(sample_id.encode()).hexdigest()
    with np.load(Path(output) / "probabilities" / name / split / f"{key}.npz") as saved:
        return saved["probability"]


def spec_signature(spec: dict, manifest: str | Path) -> dict:
    files = ("checkpoint", "weights", "decoder", "source")
    signature = {}
    for key, value in spec.items():
        if key in files and value is not None:
            signature[key] = file_hash(value)
        elif key == "source_models":
            signature[key] = list(value)
        else:
            signature[key] = value
    signature["manifest_hash"] = file_hash(manifest)
    return signature


def predict(name: str, spec: dict, split: str, manifest, roots, output, device) -> None:
    signature = spec_signature(spec, manifest)
    manifest_hash = signature["manifest_hash"]
    path = Path(output) / "probabilities" / name
    path.mkdir(parents=True, exist_ok=True)
    info = path / "spec.json"
    if info.exists() and json.loads(info.read_text(encoding="utf-8")) != signature:
        raise ValueError(f"{name} already contains predictions from a different configuration")
    info.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    directory = path / split
    directory.mkdir(exist_ok=True)
    rows = select(pd.read_csv(manifest), split)
    todo = []
    for row in rows.itertuples(index=False):
        key = hashlib.sha256(row.id.encode()).hexdigest()
        destination = directory / f"{key}.npz"
        if not destination.exists():
            todo.append((row, destination))
    if not todo:
        return

    kind = spec["kind"]
    source = None
    source_models = spec.get("source_models")
    if kind == "cnn":
        ckpt = torch.load(spec["checkpoint"], map_location="cpu", weights_only=True)
        if ckpt["manifest_hash"] != manifest_hash:
            raise ValueError("CNN checkpoint was trained with a different manifest")
        model = CnnPredictor(spec["checkpoint"], device)
    elif kind == "sam2":
        model = Sam2Adapter(
            spec["weights"],
            device,
            model_cfg=spec.get("model_cfg", "configs/sam2.1/sam2.1_hiera_s.yaml"),
        )
        if spec["prompt"] in {"auto_box", "auto_box_mask"} and source_models is None:
            ckpt = torch.load(spec["source"], map_location="cpu", weights_only=True)
            if ckpt["manifest_hash"] != manifest_hash:
                raise ValueError("Prompt CNN was trained with a different manifest")
            source = CnnPredictor(spec["source"], device)
    else:
        model = SamAdapter(spec["weights"], device, family=kind, cache=Path(output) / "embeddings")
        if "decoder" in spec:
            model.load_decoder(spec["decoder"], manifest_hash)
        if spec["prompt"] in {"auto_box", "auto_box_mask"} and source_models is None:
            ckpt = torch.load(spec["source"], map_location="cpu", weights_only=True)
            if ckpt["manifest_hash"] != manifest_hash:
                raise ValueError("Prompt CNN was trained with a different manifest")
            source = CnnPredictor(spec["source"], device)

    multi = bool(spec.get("multi_component", True))
    start = time.perf_counter()
    for index, (row, destination) in enumerate(todo, 1):
        image, mask = load_pair(row, roots)
        if kind == "cnn":
            probability = model(image, tta=spec.get("tta", False))
        elif spec["prompt"] == "oracle_point":
            if multi:
                probability = model.predict_components(image, row.image_hash, points=interior_points(mask))
            else:
                probability = model.predict(image, row.image_hash, point=interior_point(mask))
        elif spec["prompt"] == "oracle_box":
            if multi:
                probability = model.predict_components(image, row.image_hash, boxes=mask_boxes(mask))
            else:
                probability = model.predict(image, row.image_hash, box=mask_box(mask))
        elif spec["prompt"] in {"auto_box", "auto_box_mask"}:
            if source_models is not None:
                src_prob = blend_probabilities([read_prob(output, m, split, row.id) for m in source_models])
            else:
                src_prob = source(image)
            src_mask = src_prob >= spec.get("source_threshold", 0.5)
            mask_prompt = src_prob if spec["prompt"] == "auto_box_mask" else None
            if multi:
                boxes = mask_boxes(src_mask, spec.get("pad", 0.1))
                probability = model.predict_components(image, row.image_hash, boxes=boxes, mask_prob=mask_prompt)
            else:
                box = mask_box(src_mask, spec.get("pad", 0.1))
                probability = model.predict(image, row.image_hash, box=box, mask_prob=mask_prompt)
        else:
            raise ValueError(spec["prompt"])
        if probability.shape != mask.shape or not np.isfinite(probability).all():
            raise ValueError(f"Invalid prediction for {row.id}")
        save_prob(destination, probability)
        if index % 100 == 0:
            print(name, split, index, "of", len(todo), flush=True)
    print(name, split, len(todo), "new predictions in", round(time.perf_counter() - start, 1), "s")


def score_candidates(candidates: dict, split: str, manifest, roots, output) -> pd.DataFrame:
    rows = select(pd.read_csv(manifest), split)
    result = []
    models = sorted({model for candidate in candidates.values() for model in candidate["models"]})
    for row in rows.itertuples(index=False):
        image, mask = load_pair(row, roots)
        probabilities = {model: read_prob(output, model, split, row.id) for model in models}
        combinations: dict[tuple, np.ndarray] = {}
        for name, candidate in candidates.items():
            members = tuple(candidate["models"])
            weights = tuple(candidate["weights"]) if candidate.get("weights") is not None else None
            temps = tuple(candidate["temperatures"]) if candidate.get("temperatures") is not None else None
            combo_key = (members, weights, temps)
            if combo_key not in combinations:
                combinations[combo_key] = blend_probabilities(
                    [probabilities[m] for m in members],
                    weights=list(weights) if weights is not None else None,
                    temperatures=list(temps) if temps is not None else None,
                )
            prob = combinations[combo_key]
            start = time.perf_counter()
            pred = refine(prob, image, **candidate.get("post", {}))
            post_ms = (time.perf_counter() - start) * 1000.0
            raw = prob >= candidate.get("post", {}).get("threshold", 0.5)
            added, removed = pred & ~raw, raw & ~pred
            result.append(
                dict(
                    id=row.id,
                    group=row.group,
                    dataset=row.dataset,
                    split=split,
                    method=name,
                    area=row.area,
                    glare=row.glare,
                    blur_score=row.blur_score,
                    touches_edge=row.touches_edge,
                    components=row.components,
                    post_ms=post_ms,
                    recovered_px=np.count_nonzero(added & mask),
                    added_fp_px=np.count_nonzero(added & ~mask),
                    removed_fp_px=np.count_nonzero(removed & ~mask),
                    removed_tp_px=np.count_nonzero(removed & mask),
                    **mask_metrics(pred, mask),
                )
            )
    return pd.DataFrame(result)
