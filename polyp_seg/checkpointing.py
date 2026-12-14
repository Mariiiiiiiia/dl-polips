"""Atomic epoch checkpointing, resumable training state, and early stopping."""

from __future__ import annotations

import os
import random
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
import torch


def atomic_write(path: str | Path, write) -> None:
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def log_line(name: str, row: dict) -> str:
    return (
        f"{name} | epoch {int(row['epoch']):03d} | loss {row['loss']:.5f} | "
        f"val Dice {row['val_dice']:.5f} | val IoU {row['val_iou']:.5f} | "
        f"lr {row['lr']:.3g} | {row['seconds']:.1f} s"
    )


def epoch_path(path: Path, epoch: int) -> Path:
    return path / "epochs" / f"epoch_{epoch:03d}.pt"


class EarlyStopping:
    """Stop training when validation Dice does not improve by at least min_delta for patience epochs."""

    def __init__(self, patience: int | None = None, min_delta: float = 1e-4, min_epochs: int = 1):
        self.patience = patience
        self.min_delta = float(min_delta)
        self.min_epochs = int(min_epochs)

    def should_stop(self, history: list[dict]) -> bool:
        if self.patience is None or self.patience <= 0 or len(history) < self.min_epochs:
            return False
        best_val = -float("inf")
        stale = 0
        for row in history:
            score = float(row["val_dice"])
            if score > best_val + self.min_delta:
                best_val = score
                stale = 0
            else:
                stale += 1
        return stale >= self.patience


def sync_outputs(path: Path, state: dict, best_epoch_on_disk: int | None = None) -> None:
    best = path / "best.pt"
    epoch = state["best_epoch"]
    if best_epoch_on_disk != epoch or not best.exists():
        atomic_write(best, lambda temp: shutil.copyfile(epoch_path(path, epoch), temp))
    history = state["history"]
    atomic_write(path / "history.csv", lambda temp: pd.DataFrame(history).to_csv(temp, index=False))
    lines = "\n".join(log_line(path.name, row) for row in history) + "\n"
    atomic_write(path / "train.log", lambda temp: temp.write_text(lines, encoding="utf-8"))


def read_progress(path: Path, epochs: int) -> tuple[dict | None, bool]:
    last = path / "last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        best = path / "best.pt"
        best_epoch_on_disk = torch.load(best, map_location="cpu", weights_only=True)["epoch"] if best.exists() else None
        sync_outputs(path, state, best_epoch_on_disk)
        done = state["epoch"] >= epochs or bool(state.get("early_stopped", False))
        return state, done
    history_path = path / "history.csv"
    if (path / "best.pt").is_file() and history_path.is_file():
        df = pd.read_csv(history_path)
        early_done = "early_stopped" in df.columns and bool(df["early_stopped"].iloc[-1])
        return None, (len(df) >= epochs or early_done)
    return None, False


def restore(state: dict | None, model, optimizer, scheduler, device, scaler=None, rng=None) -> list[dict]:
    if state is None:
        return []
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if scaler is not None and state.get("scaler") is not None:
        scaler.load_state_dict(state["scaler"])
    if rng is not None and state.get("numpy_rng") is not None:
        rng.bit_generator.state = state["numpy_rng"]
    random.setstate(state["python_rng"])
    torch.set_rng_state(state["torch_rng"])
    if device.type == "cuda" and state.get("cuda_rng") is not None:
        torch.cuda.set_rng_state(state["cuda_rng"], device)
    return list(state["history"])


def save_epoch(
    path: Path,
    meta: dict,
    history: list[dict],
    model,
    optimizer,
    scheduler,
    device,
    scaler=None,
    rng=None,
    early_stopped: bool = False,
) -> None:
    epoch = history[-1]["epoch"]
    params = {**meta, "model": model.state_dict(), "epoch": epoch}
    destination = epoch_path(path, epoch)
    destination.parent.mkdir(exist_ok=True)
    atomic_write(destination, lambda temp: torch.save(params, temp))
    best_epoch = max(history, key=lambda row: row["val_dice"])["epoch"]
    state = {
        **params,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict() if scaler is not None else None,
        "numpy_rng": rng.bit_generator.state if rng is not None else None,
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
        "history": history,
        "best_epoch": best_epoch,
        "early_stopped": bool(early_stopped),
    }
    atomic_write(path / "last.pt", lambda temp: torch.save(state, temp))
    best_epoch_before = max(history[:-1], key=lambda row: row["val_dice"])["epoch"] if len(history) > 1 else None
    sync_outputs(path, state, best_epoch_before)
    suffix = " [early stop]" if early_stopped else ""
    print(log_line(path.name, history[-1]) + suffix, flush=True)
