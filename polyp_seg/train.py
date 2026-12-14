"""Training loops for CNN/Transformer models and SAM mask decoder with early stopping."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .checkpointing import EarlyStopping, read_progress, restore, save_epoch
from .cnn import CnnDataset, build_cnn, cnn_input, seed_everything, segmentation_loss
from .data import file_hash, inpaint_glare, load_pair, select
from .metrics import mask_metrics
from .sam import SamAdapter, mask_boxes


def run_dir(output: str | Path, name: str, config: dict, manifest: str | Path, base_hash: str | None = None):
    path = Path(output) / "runs" / name
    metadata = dict(config=config, manifest_hash=file_hash(manifest), base_hash=base_hash)
    path.mkdir(parents=True, exist_ok=True)
    info = path / "config.json"
    if info.exists() and json.loads(info.read_text(encoding="utf-8")) != metadata:
        raise ValueError(f"{path} already belongs to a different configuration")
    info.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return path, metadata


def train_cnn(name: str, config: dict, manifest, roots, output, device, workers: int = 0) -> Path:
    seed_everything(config["seed"])
    path, meta = run_dir(output, name, config, manifest)
    progress, complete = read_progress(path, config["epochs"])
    if complete:
        return path
    frame = pd.read_csv(manifest)
    rows = select(frame, "train", config["n"])
    val = select(frame, "val")
    size = config["size"]
    use_glare = bool(config.get("inpaint_glare", False))
    use_norm = bool(config.get("normalize", True))
    weight_decay = float(config.get("weight_decay", 1e-4))
    dataset = CnnDataset(rows, roots, size, config["aug"], use_inpaint_glare=use_glare, normalize=use_norm)
    loader = DataLoader(
        dataset,
        batch_size=min(config["batch"], len(dataset)),
        shuffle=True,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        drop_last=len(dataset) % config["batch"] == 1 and len(dataset) > 1,
    )
    model = build_cnn(config, pretrained=progress is None).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"], weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])
    amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    stopper = EarlyStopping(
        patience=config.get("patience"),
        min_delta=config.get("min_delta", 1e-4),
        min_epochs=config.get("min_epochs", 1),
    )
    history = restore(progress, model, optimizer, scheduler, device, scaler=scaler)
    del progress

    for epoch in range(len(history) + 1, config["epochs"] + 1):
        start = time.perf_counter()
        model.train()
        losses = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                loss = segmentation_loss(model(x), y, config["loss"])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            losses.append(loss.detach().item())
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        model.eval()
        scores = []
        with torch.inference_mode():
            for row in val.itertuples(index=False):
                image, mask = load_pair(row, roots)
                if use_glare:
                    image = inpaint_glare(image)
                probability = model(cnn_input(image, size, normalize=use_norm)[None].to(device)).sigmoid()
                pred = (
                    torch.nn.functional.interpolate(probability, mask.shape, mode="bilinear", align_corners=False)[0, 0]
                    .cpu()
                    .numpy()
                    >= 0.5
                )
                scores.append(mask_metrics(pred, mask))
        mean = pd.DataFrame(scores).mean()
        row_entry = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            val_dice=float(mean.dice),
            val_iou=float(mean.iou),
            lr=lr,
            seconds=time.perf_counter() - start,
            early_stopped=False,
        )
        history.append(row_entry)
        should_stop = stopper.should_stop(history)
        row_entry["early_stopped"] = bool(should_stop)
        save_epoch(path, meta, history, model, optimizer, scheduler, device, scaler=scaler, early_stopped=should_stop)
        if should_stop:
            break
    return path


def train_sam(name: str, config: dict, manifest, roots, output, device, weights) -> Path:
    seed_everything(config["seed"])
    base_hash = file_hash(weights)
    path, meta = run_dir(output, name, config, manifest, base_hash)
    progress, complete = read_progress(path, config["epochs"])
    if complete:
        return path
    adapter = SamAdapter(weights, device, cache=Path(output) / "embeddings")
    frame = pd.read_csv(manifest)
    train = list(select(frame, "train", config["n"]).itertuples(index=False))
    val = list(select(frame, "val").itertuples(index=False))
    decoder = adapter.model.mask_decoder.requires_grad_(True)
    optimizer = torch.optim.AdamW(decoder.parameters(), lr=config["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])
    rng = np.random.default_rng(config["seed"])
    use_hflip = bool(config.get("hflip", True))
    bidirectional = bool(config.get("bidirectional_jitter", True))
    stopper = EarlyStopping(
        patience=config.get("patience"),
        min_delta=config.get("min_delta", 1e-4),
        min_epochs=config.get("min_epochs", 1),
    )
    history = restore(progress, decoder, optimizer, scheduler, device, rng=rng)
    del progress

    for epoch in range(len(history) + 1, config["epochs"] + 1):
        start = time.perf_counter()
        decoder.train()
        losses = []
        order = rng.permutation(len(train))
        for offset in range(0, len(train), config["batch"]):
            batch = order[offset : offset + config["batch"]]
            optimizer.zero_grad(set_to_none=True)
            items = []
            for idx in batch:
                row = train[idx]
                image, mask = load_pair(row, roots)
                do_flip = use_hflip and bool(rng.random() < 0.5)
                if do_flip:
                    mask = np.ascontiguousarray(mask[:, ::-1])
                boxes = mask_boxes(mask, config["jitter"], rng, bidirectional=bidirectional)
                if not boxes:
                    continue
                embedding = adapter.encode(image, row.image_hash, hflip=do_flip)
                # Train on each polyp component box (or single box if 1 component) so multi-polyp frames stay crisp.
                for box in boxes:
                    logits, _ = adapter.decode(embedding, mask.shape, box=box)
                    target = adapter.low_res_target(mask, logits.shape[-2:])
                    items.append(segmentation_loss(logits, target))
            if items:
                loss = torch.stack(items).mean()
                loss.backward()
                optimizer.step()
                losses.append(loss.detach().item())
        if not losses:
            raise ValueError("No SAM training sample contained a foreground mask")
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        decoder.eval()
        scores = []
        for row in val:
            image, mask = load_pair(row, roots)
            prob = adapter.predict_components(image, row.image_hash, boxes=mask_boxes(mask))
            scores.append(mask_metrics(prob >= 0.5, mask))
        mean = pd.DataFrame(scores).mean()
        row_entry = dict(
            epoch=epoch,
            loss=float(np.mean(losses)),
            val_dice=float(mean.dice),
            val_iou=float(mean.iou),
            lr=lr,
            seconds=time.perf_counter() - start,
            early_stopped=False,
        )
        history.append(row_entry)
        should_stop = stopper.should_stop(history)
        row_entry["early_stopped"] = bool(should_stop)
        save_epoch(path, meta, history, decoder, optimizer, scheduler, device, rng=rng, early_stopped=should_stop)
        if should_stop:
            break
    return path
