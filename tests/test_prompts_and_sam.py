"""Tests for multi-component prompts, bidirectional box jitter, and mask input conversion."""

import numpy as np

from polyp_seg.sam import interior_points, mask_box, mask_boxes, prob_to_sam_mask_input


def test_mask_boxes_splits_multiple_polyps():
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:25, 10:25] = True
    mask[70:90, 75:95] = True
    # Tiny 1-pixel noise should be ignored when real polyps exist
    mask[50, 50] = True

    boxes = mask_boxes(mask, pad=0.0)
    assert len(boxes) == 2
    areas = sorted((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
    assert areas[0] == 15 * 15
    assert areas[1] == 20 * 20

    # Compare against legacy single union box (which would be 85x80)
    single = mask_box(mask, pad=0.0)
    assert (single[2] - single[0]) * (single[3] - single[1]) > 5000


def test_interior_points_multi_component():
    mask = np.zeros((80, 80), dtype=bool)
    mask[10:30, 10:30] = True
    mask[50:70, 50:70] = True
    pts = interior_points(mask)
    assert len(pts) == 2
    for pt in pts:
        x, y = int(pt[0, 0]), int(pt[0, 1])
        assert mask[y, x]


def test_bidirectional_jitter_shrinks_and_expands():
    mask = np.zeros((100, 100), dtype=bool)
    mask[30:70, 30:70] = True
    rng = np.random.default_rng(123)
    shrunk = False
    expanded = False
    for _ in range(50):
        box = mask_box(mask, pad=0.2, rng=rng, bidirectional=True)
        assert box is not None
        assert 0.0 <= box[0] < box[2] <= 100.0
        assert 0.0 <= box[1] < box[3] <= 100.0
        assert (box[2] - box[0]) >= 4.0 and (box[3] - box[1]) >= 4.0
        if box[0] > 30.0 or box[2] < 70.0:
            shrunk = True
        if box[0] < 30.0 or box[2] > 70.0:
            expanded = True
    assert shrunk and expanded


def test_prob_to_sam_mask_input_shape_and_finite():
    prob = np.full((120, 160), 0.75, dtype=np.float32)
    mask_in = prob_to_sam_mask_input(prob, transformed_size=(768, 1024), img_size=1024, low_res=256)
    assert mask_in.shape == (1, 256, 256)
    assert np.isfinite(mask_in).all()
    assert mask_in[0, 10, 10] > 0.0
    assert mask_in[0, 240, 10] < 0.0  # padded bottom area
