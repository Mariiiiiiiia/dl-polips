"""Export best weights archive and clean training log notebooks."""

from __future__ import annotations

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat
import pandas as pd

from .checkpointing import atomic_write


def export_training(output: str | Path, label: str, runs: list[str]) -> tuple[Path, Path]:
    """Package the selected best inference weights and write a separate notebook with real logs."""
    output = Path(output)
    runs = list(dict.fromkeys(runs))
    if not runs or not all(Path(run).name == run and run not in {".", ".."} for run in runs):
        raise ValueError("Provide at least one valid run name")
    weights = {run: output / "runs" / run / "best.pt" for run in runs}
    for path in weights.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    target = output / f"{label}_best_weights.zip"

    def write_zip(path: Path) -> None:
        with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=1) as archive:
            for weight in weights.values():
                archive.write(weight, weight.relative_to(output).as_posix())

    atomic_write(target, write_zip)

    cells = [
        nbformat.v4.new_markdown_cell(
            "# Логи обучения\n\n"
            "Отчёт собран из фактических логов и CSV. Исходный ноутбук со всеми "
            "выводами ячеек доступен в сохранённой версии Kaggle."
        )
    ]
    for run, weight in weights.items():
        directory = weight.parent
        cells.append(nbformat.v4.new_markdown_cell(f"## {run}"))
        csv = directory / "history.csv"
        log = directory / "train.log"
        if csv.is_file():
            history = pd.read_csv(csv)
            best = history.loc[history.val_dice.idxmax()]
            early = " (early stop)" if "early_stopped" in history.columns and bool(history["early_stopped"].iloc[-1]) else ""
            cells.append(
                nbformat.v4.new_markdown_cell(
                    f"Эпох записано: {len(history)}{early}. Лучшая эпоха: {int(best.epoch)}. "
                    f"Dice на val: {best.val_dice:.5f}. Приведены все записанные эпохи."
                )
            )
            text = log.read_text(encoding="utf-8").strip() if log.is_file() else history.to_string(index=False)
            cells.append(nbformat.v4.new_markdown_cell(f"```text\n{text}\n```"))
        else:
            cells.append(nbformat.v4.new_markdown_cell("Импортированы веса. История обучения отсутствует в этой сессии."))
    report = nbformat.v4.new_notebook(cells=cells)
    report_path = output / f"{label}_training_logs.ipynb"
    atomic_write(report_path, lambda path: nbformat.write(report, path))
    return target, report_path
