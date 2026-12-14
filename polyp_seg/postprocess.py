"""Mask post-processing (hole filling, edge-gated growth, guided filter) and probability calibration."""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import minimize_scalar

CONNECTIVITY = np.ones((3, 3), dtype=bool)


def logit(probability: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(probability, dtype=np.float32), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(z, dtype=np.float32), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def calibrate_prob(probability: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("Temperature must be positive")
    if abs(temperature - 1.0) < 1e-6:
        return np.asarray(probability, dtype=np.float32)
    return sigmoid(logit(probability) / float(temperature))


def fit_temperature(probabilities: list[np.ndarray], masks: list[np.ndarray], subsample: int = 200_000) -> float:
    """Fit scalar temperature T minimizing pixelwise binary cross-entropy on validation frames."""
    if len(probabilities) != len(masks) or not probabilities:
        raise ValueError("Need non-empty matching lists of probabilities and masks")
    rng = np.random.default_rng(42)
    z_parts, y_parts = [], []
    per_image = max(1, subsample // len(probabilities))
    for prob, mask in zip(probabilities, masks):
        flat_z = logit(prob).ravel()
        flat_y = mask.astype(np.float32).ravel()
        if len(flat_z) > per_image:
            idx = rng.choice(len(flat_z), size=per_image, replace=False)
            flat_z, flat_y = flat_z[idx], flat_y[idx]
        z_parts.append(flat_z)
        y_parts.append(flat_y)
    z = np.concatenate(z_parts)
    y = np.concatenate(y_parts)

    def nll(temp: float) -> float:
        scaled = z / temp
        # Numerically stable BCE with logits: max(x, 0) - x*y + log(1 + exp(-|x|))
        loss = np.maximum(scaled, 0.0) - scaled * y + np.log1p(np.exp(-np.abs(scaled)))
        return float(loss.mean())

    result = minimize_scalar(nll, bounds=(0.15, 10.0), method="bounded")
    return float(result.x)


def blend_probabilities(
    probabilities: list[np.ndarray],
    weights: list[float] | None = None,
    temperatures: list[float] | None = None,
) -> np.ndarray:
    """Weighted average of (optionally temperature-calibrated) probability maps."""
    if not probabilities:
        raise ValueError("No probability maps to blend")
    if temperatures is not None:
        calibrated = [calibrate_prob(p, t) for p, t in zip(probabilities, temperatures)]
    else:
        calibrated = [np.asarray(p, dtype=np.float32) for p in probabilities]
    if len(calibrated) == 1:
        return calibrated[0]
    if weights is None:
        return np.mean(calibrated, axis=0).astype(np.float32)
    w = np.asarray(weights, dtype=np.float32)
    if len(w) != len(calibrated) or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Invalid blend weights")
    w = w / w.sum()
    return np.tensordot(w, np.stack(calibrated, axis=0), axes=(0, 0)).astype(np.float32)


def guided_refine(probability: np.ndarray, image: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Edge-preserving Guided Filter (He et al., TPAMI 2013) snapping soft masks to mucosal edges."""
    guide = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    src = np.asarray(probability, dtype=np.float32)
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_32F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_32F, ksize)
    mean_ip = cv2.boxFilter(guide * src, cv2.CV_32F, ksize)
    cov_ip = mean_ip - mean_i * mean_p
    mean_ii = cv2.boxFilter(guide * guide, cv2.CV_32F, ksize)
    var_i = np.maximum(mean_ii - mean_i * mean_i, 0.0)
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_32F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, ksize)
    return np.clip(mean_a * guide + mean_b, 0.0, 1.0)


def refine(
    probability: np.ndarray,
    image: np.ndarray,
    mode: str = "raw",
    threshold: float = 0.5,
    low: float = 0.35,
    high: float = 0.65,
    hole_ratio: float = 0.08,
    edge_limit: float = 0.22,
    min_area: float = 0.0003,
    guided_radius: int = 8,
    guided_eps: float = 1e-3,
) -> np.ndarray:
    """Post-process a probability map into a binary polyp mask."""
    valid_modes = {"raw", "fill_all", "closing", "filter", "holes", "grow", "full", "guided", "guided_full"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown postprocessing mode {mode}")

    prob = guided_refine(probability, image, radius=guided_radius, eps=guided_eps) if mode in {"guided", "guided_full"} else probability
    base = prob >= threshold
    if mode in {"raw", "guided"} or not base.any():
        return base
    if mode == "fill_all":
        return ndi.binary_fill_holes(base)
    if mode == "closing":
        radius = max(1, round(0.005 * min(base.shape)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        return cv2.morphologyEx(base.astype("uint8"), cv2.MORPH_CLOSE, kernel).astype(bool)

    seed = prob >= high
    mask = base.copy()
    if mode in {"filter", "full", "guided_full"}:
        labels, _ = ndi.label(base, CONNECTIVITY)
        areas = np.bincount(labels.ravel())
        keep = areas >= max(2, round(min_area * base.size))
        keep[np.unique(labels[seed & base])] = True
        keep[0] = False
        mask = keep[labels]
    if not mask.any():
        return mask

    if mode in {"grow", "full", "guided_full"}:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        gx = cv2.Sobel(gray, -1, 1, 0, scale=0.25)
        gy = cv2.Sobel(gray, -1, 0, 1, scale=0.25)
        edge = np.hypot(gx, gy)
        radius = max(1, round(0.015 * min(mask.shape)))
        near_boundary = ndi.distance_transform_edt(~mask) <= radius
        allowed = (prob >= low) & (edge < edge_limit) & near_boundary
        grown = ndi.binary_propagation(seed & mask, structure=CONNECTIVITY, mask=mask | allowed)
        mask |= grown

    if mode in {"holes", "full", "guided_full"}:
        holes = ndi.binary_fill_holes(mask) & ~mask
        components, count = ndi.label(holes)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        glare = (hsv[..., 2] > 232) & (hsv[..., 1] < 60)
        ownership, _ = ndi.label(mask, CONNECTIVITY)
        component_sizes = np.bincount(ownership.ravel())
        slices = ndi.find_objects(components)
        for label in range(1, count + 1):
            sy, sx = slices[label - 1]
            region = (slice(max(0, sy.start - 1), sy.stop + 1), slice(max(0, sx.start - 1), sx.stop + 1))
            hole = components[region] == label
            ring = ndi.binary_dilation(hole, structure=CONNECTIVITY) & ~hole
            neighbors = np.unique(ownership[region][ring])
            neighbors = neighbors[neighbors != 0]
            if len(neighbors) != 1 or hole.sum() > max(1, hole_ratio * component_sizes[neighbors[0]]):
                continue
            support = prob[region][ring & mask[region]]
            if support.mean() >= high and (prob[region][hole].mean() >= low or glare[region][hole].mean() >= 0.35):
                mask[region] |= hole
    return mask
