"""Workspace initialization helper for Kaggle and local notebook runs."""

from __future__ import annotations

import shutil
from pathlib import Path

import torch


def setup_workspace(
    output: str | Path,
    import_artifacts: list[str | Path] = (),
    best_weight_zips: list[str | Path] = (),
    import_resume_state: bool = False,
    manifest_input: str | Path | None = None,
    require_manifest: bool = True,
) -> tuple[Path, Path, torch.device]:
    """Copy imported artifacts, unpack weight archives, verify manifest, and return (OUTPUT, MANIFEST, DEVICE)."""
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    ignored = ("embeddings",) if import_resume_state else ("embeddings", "epochs", "last.pt")
    for source in map(Path, import_artifacts):
        shutil.copytree(source, out, dirs_exist_ok=True, ignore=shutil.ignore_patterns(*ignored))
    for archive in map(Path, best_weight_zips):
        shutil.unpack_archive(archive, out)
    manifest = out / "manifest.csv" if manifest_input is None else Path(manifest_input)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_manifest and not manifest.is_file():
        raise FileNotFoundError("Подключите manifest.csv из ноутбука 00 через MANIFEST_INPUT или IMPORT_ARTIFACTS")
    return out, manifest, device
