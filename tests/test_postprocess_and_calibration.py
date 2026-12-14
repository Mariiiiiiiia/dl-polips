"""Tests for glare-aware post-processing, guided filter, glare inpainting, and calibration."""

import numpy as np

from polyp_seg.data import inpaint_glare
from polyp_seg.postprocess import (
    blend_probabilities,
    calibrate_prob,
    fit_temperature,
    guided_refine,
    refine,
)


def test_glare_hole_filled_selectively():
    image = np.full((100, 100, 3), [180, 90, 90], dtype=np.uint8)
    prob = np.full((100, 100), 0.05, dtype=np.float32)
    # Polyp disk
    prob[20:80, 20:80] = 0.90
    # Small bright glare spot inside polyp causing probability drop
    image[46:54, 46:54] = [255, 252, 252]
    prob[46:54, 46:54] = 0.10

    raw = refine(prob, image, mode="raw", threshold=0.5)
    filled = refine(prob, image, mode="holes", threshold=0.5, low=0.35, high=0.65)
    assert not raw[50, 50]
    assert filled[50, 50]


def test_inpaint_glare_attenuates_bright_spot():
    image = np.full((64, 64, 3), [170, 80, 80], dtype=np.uint8)
    image[28:36, 28:36] = [255, 255, 255]
    cleaned = inpaint_glare(image)
    assert cleaned.shape == image.shape
    assert cleaned[32, 32, 0] < 220
    assert cleaned[32, 32, 1] < 140


def test_guided_refine_stays_bounded_and_sharp():
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[:, 32:] = 200
    prob = np.zeros((64, 64), dtype=np.float32)
    prob[:, 30:] = 0.9
    out = guided_refine(prob, image, radius=4, eps=1e-3)
    assert out.shape == prob.shape
    assert out.min() >= 0.0 and out.max() <= 1.0
    assert out[32, 50] > 0.8 and out[32, 10] < 0.2


def test_temperature_calibration_and_blending():
    rng = np.random.default_rng(7)
    # Overconfident logits (typical of SAM)
    true_p = rng.uniform(0.1, 0.9, size=(64, 64)).astype(np.float32)
    mask = rng.random((64, 64)) < true_p
    overconf = 1.0 / (1.0 + np.exp(-5.0 * np.log(true_p / (1.0 - true_p))))

    temp = fit_temperature([overconf], [mask])
    assert temp > 1.5  # softens overconfident predictions

    cal = calibrate_prob(overconf, temp)
    blended = blend_probabilities([overconf, cal], weights=[0.3, 0.7], temperatures=[temp, 1.0])
    assert blended.shape == overconf.shape
    assert np.isfinite(blended).all()
