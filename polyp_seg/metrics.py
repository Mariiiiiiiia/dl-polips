"""Segmentation metrics (Dice, IoU, Boundary IoU) and paired bootstrap intervals."""

from __future__ import annotations

import cv2
import numpy as np


def fraction(num: float, den: float, empty: float = 1.0) -> float:
    return float(num / den) if den else empty


def border_band(mask: np.ndarray, radius: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    inner = cv2.erode(mask.astype("uint8"), kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask & ~inner.astype(bool)


def mask_metrics(pred: np.ndarray, target: np.ndarray) -> dict[str, float | bool]:
    overlap = np.count_nonzero(pred & target)
    positive = np.count_nonzero(target)
    predicted = np.count_nonzero(pred)
    radius = max(1, round(0.02 * np.hypot(*target.shape)))
    pred_border, true_border = border_band(pred, radius), border_band(target, radius)
    return dict(
        dice=fraction(2 * overlap, predicted + positive),
        iou=fraction(overlap, predicted + positive - overlap),
        boundary_iou=fraction(
            np.count_nonzero(pred_border & true_border),
            np.count_nonzero(pred_border | true_border),
        ),
        precision=fraction(overlap, predicted, float(positive == 0)),
        recall=fraction(overlap, positive),
        fp_area=float((pred & ~target).mean()),
        fn_area=float((~pred & target).mean()),
        empty_prediction=bool(predicted == 0),
    )


def paired_interval(delta, groups=None, seed: int = 42, draws: int = 2000) -> np.ndarray:
    delta = np.asarray(delta, dtype=float)
    if not len(delta):
        raise ValueError("No paired observations")
    groups = np.arange(len(delta)) if groups is None else np.asarray(groups)
    unique, indices = np.unique(groups, return_inverse=True)
    if len(unique) < 2:
        raise ValueError("Need at least two independent resampling units")
    sums = np.bincount(indices, weights=delta)
    counts = np.bincount(indices)
    rng = np.random.default_rng(seed)
    samples = rng.integers(len(unique), size=(draws, len(unique)))
    means = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    return np.quantile(means, [0.025, 0.975])
