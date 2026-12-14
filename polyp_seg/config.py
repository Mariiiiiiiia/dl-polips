"""Experiment configurations, naming conventions, and candidate grids."""

from __future__ import annotations

import math
from pathlib import Path

SIZES = (10, 50, 200, 800)

CNN = dict(
    arch="unet",
    encoder="resnet34",
    weights="imagenet",
    size=320,
    aug="geo",
    loss="bce_dice",
    batch=8,
    epochs=20,
    lr=3e-4,
    n=800,
    seed=42,
    patience=6,
    min_delta=1e-4,
    min_epochs=8,
    inpaint_glare=False,
)

SAM = dict(
    batch=4,
    epochs=10,
    lr=1e-4,
    jitter=0.15,
    hflip=True,
    bidirectional_jitter=True,
    n=800,
    seed=42,
    patience=4,
    min_delta=1e-4,
    min_epochs=4,
)

ABLATIONS = {
    "unet_noaug": {**CNN, "aug": "none"},
    "unet_strong": {**CNN, "aug": "strong"},
    "unet_boundary": {**CNN, "loss": "boundary"},
    "unet_glare_inpaint": {**CNN, "inpaint_glare": True},
    "unetpp": {**CNN, "arch": "unetpp"},
    "deeplab": {**CNN, "arch": "deeplabv3plus"},
    "segformer_b2": {**CNN, "arch": "segformer", "encoder": "mit_b2", "lr": 1e-4},
    "unet_448": {**CNN, "size": 448, "batch": 8},
}

TRAINING_FACTOR_ABLATIONS = {
    "unet_scratch": {**CNN, "weights": None},
    "unet_no_norm": {**CNN, "normalize": False},
    "unet_no_wd": {**CNN, "weight_decay": 0.0},
    "unet_wd1e2": {**CNN, "weight_decay": 1e-2},
}


def scaled_epochs(base_epochs: int, n: int, batch: int, min_steps: int, max_epochs: int) -> int:
    """Scale epoch count on small subsets so models receive enough gradient steps."""
    steps_per_epoch = max(1, math.ceil(n / max(1, batch)))
    needed = math.ceil(min_steps / steps_per_epoch)
    return int(min(max_epochs, max(base_epochs, needed)))


def baseline_name(n: int = 800, seed: int = 42) -> str:
    return f"unet_n{n}_s{seed}"


def decoder_name(n: int = 800, seed: int = 42) -> str:
    return f"sam_decoder_n{n}_s{seed}"


def checkpoint(output: str | Path, name: str) -> Path:
    return Path(output) / "runs" / name / "best.pt"


def cnn_spec(output: str | Path, name: str, tta: bool | str = False) -> dict:
    return dict(kind="cnn", checkpoint=checkpoint(output, name), tta=tta)


def sam_spec(
    kind: str,
    weights: str | Path,
    prompt: str,
    source: str | Path | None = None,
    decoder: str | Path | None = None,
    model_cfg: str | None = None,
    multi_component: bool = True,
    pad: float = 0.1,
) -> dict:
    spec: dict = dict(kind=kind, weights=weights, prompt=prompt, multi_component=multi_component)
    if prompt in {"auto_box", "auto_box_mask"}:
        spec["pad"] = pad
    if source is not None:
        spec["source"] = source
    if decoder is not None:
        spec["decoder"] = decoder
    if model_cfg is not None:
        spec["model_cfg"] = model_cfg
    return spec


def prompt_specs(
    output: str | Path,
    sam_weights: str | Path,
    medsam_weights: str | Path,
    sam2_weights: str | Path | None = None,
    sam2_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
) -> dict:
    source = checkpoint(output, baseline_name())
    specs = {
        "sam_point_gt": sam_spec("sam", sam_weights, "oracle_point"),
        "sam_box_gt": sam_spec("sam", sam_weights, "oracle_box"),
        "sam_box_auto": sam_spec("sam", sam_weights, "auto_box", source=source),
        "medsam_box_gt": sam_spec("medsam", medsam_weights, "oracle_box"),
        "medsam_box_auto": sam_spec("medsam", medsam_weights, "auto_box", source=source),
    }
    if sam2_weights is not None and Path(sam2_weights).is_file():
        specs["sam2_point_gt"] = sam_spec("sam2", sam2_weights, "oracle_point", model_cfg=sam2_cfg)
        specs["sam2_box_gt"] = sam_spec("sam2", sam2_weights, "oracle_box", model_cfg=sam2_cfg)
        specs["sam2_box_auto"] = sam_spec("sam2", sam2_weights, "auto_box", source=source, model_cfg=sam2_cfg)
    return specs


def curve_specs(output: str | Path, sam_weights: str | Path, seeds: tuple[int, ...] = (42,)) -> dict:
    specs = {}
    for seed in seeds:
        for n in SIZES:
            cnn, decoder = baseline_name(n, seed), decoder_name(n, seed)
            specs[cnn] = cnn_spec(output, cnn)
            specs[f"{decoder}_gt"] = sam_spec("sam", sam_weights, "oracle_box", decoder=checkpoint(output, decoder))
            specs[f"{decoder}_auto"] = sam_spec(
                "sam", sam_weights, "auto_box", source=checkpoint(output, cnn), decoder=checkpoint(output, decoder)
            )
    return specs


def raw_candidates(names) -> dict:
    return {name: {"models": [name], "post": {"mode": "raw", "threshold": 0.5}} for name in names}


def post_grid(members: list[str], weights: list[float] | None = None, temperatures: list[float] | None = None) -> dict:
    """Build validation ablation grid for mask post-processing."""
    base_cfg: dict = {"models": list(members)}
    if weights is not None:
        base_cfg["weights"] = list(weights)
    if temperatures is not None:
        base_cfg["temperatures"] = list(temperatures)

    candidates = {}
    for threshold in (0.4, 0.5, 0.6):
        prefix = f"t{threshold}"
        low, high = threshold - 0.15, threshold + 0.15
        for mode in ("raw", "fill_all", "closing", "filter", "holes", "grow", "guided", "full", "guided_full"):
            candidates[f"{prefix}_{mode}"] = {
                **base_cfg,
                "post": dict(mode=mode, threshold=threshold, low=low, high=high),
            }
        for ratio in (0.035, 0.15):
            candidates[f"{prefix}_full_h{ratio}"] = {
                **base_cfg,
                "post": dict(mode="full", threshold=threshold, low=low, high=high, hole_ratio=ratio),
            }
        for edge in (0.12, 0.32):
            candidates[f"{prefix}_full_e{edge}"] = {
                **base_cfg,
                "post": dict(mode="full", threshold=threshold, low=low, high=high, edge_limit=edge),
            }
    return candidates
