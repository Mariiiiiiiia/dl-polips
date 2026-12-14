"""Tests for learning-curve epoch scaling, early stopping, losses, and metrics."""

import numpy as np
import pandas as pd
import torch

from polyp_seg.checkpointing import EarlyStopping, read_progress
from polyp_seg.cnn import cnn_input, segmentation_loss
from polyp_seg.config import ABLATIONS, CNN, TRAINING_FACTOR_ABLATIONS, SAM, scaled_epochs
from polyp_seg.metrics import mask_metrics, paired_interval


def test_scaled_epochs_for_small_subsets():
    e10 = scaled_epochs(CNN["epochs"], 10, CNN["batch"], min_steps=400, max_epochs=120)
    e50 = scaled_epochs(CNN["epochs"], 50, CNN["batch"], min_steps=400, max_epochs=120)
    e800 = scaled_epochs(CNN["epochs"], 800, CNN["batch"], min_steps=400, max_epochs=120)
    assert e10 == 120
    assert e50 > CNN["epochs"]
    assert e800 == CNN["epochs"]
    assert "segformer_b2" in ABLATIONS
    assert "unet_glare_inpaint" in ABLATIONS
    assert {"unet_scratch", "unet_no_norm", "unet_no_wd", "unet_wd1e2"} <= set(TRAINING_FACTOR_ABLATIONS)
    assert SAM["hflip"] is True and SAM["bidirectional_jitter"] is True


def test_cnn_input_normalization_toggle():
    img = np.full((64, 64, 3), 255, dtype=np.uint8)
    t_norm = cnn_input(img, 32, normalize=True)
    t_raw = cnn_input(img, 32, normalize=False)
    assert t_raw.min().item() >= 0.0 and abs(t_raw.max().item() - 1.0) < 1e-5
    assert t_norm.max().item() > 2.0


def test_early_stopping_trigger_and_resume_completion(tmp_path):
    stopper = EarlyStopping(patience=3, min_delta=1e-3, min_epochs=4)
    hist = [
        {"epoch": 1, "val_dice": 0.50},
        {"epoch": 2, "val_dice": 0.70},
        {"epoch": 3, "val_dice": 0.70},
    ]
    assert not stopper.should_stop(hist)  # below min_epochs
    hist.append({"epoch": 4, "val_dice": 0.7005})  # below min_delta
    assert not stopper.should_stop(hist)  # stale=2 < 3
    hist.append({"epoch": 5, "val_dice": 0.699})  # stale=3 == patience
    assert stopper.should_stop(hist)

    # Verify read_progress recognizes early_stopped in history.csv
    (tmp_path / "best.pt").write_bytes(b"stub")
    df = pd.DataFrame([{**r, "early_stopped": r["epoch"] == 5} for r in hist])
    df.to_csv(tmp_path / "history.csv", index=False)
    state, done = read_progress(tmp_path, epochs=20)
    assert state is None and done is True


def test_losses_and_metrics():
    logits = torch.randn(2, 1, 32, 32, requires_grad=True)
    target = (torch.rand(2, 1, 32, 32) > 0.5).float()
    for loss_name in ("bce_dice", "boundary"):
        loss = segmentation_loss(logits, target, loss_name)
        assert torch.isfinite(loss)
        loss.backward()
        assert logits.grad is not None
        logits.grad.zero_()

    mask = np.zeros((50, 50), dtype=bool)
    mask[10:30, 10:30] = True
    perfect = mask_metrics(mask, mask)
    assert perfect["dice"] == 1.0 and perfect["boundary_iou"] == 1.0
    lo, hi = paired_interval([0.05, 0.03, 0.04, 0.06, 0.02], seed=42, draws=500)
    assert 0.0 < lo < hi < 0.1
