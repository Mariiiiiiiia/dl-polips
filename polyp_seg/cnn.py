"""CNN and Transformer segmentation models, losses, datasets, and TTA predictor."""

from __future__ import annotations

import random

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .data import augment, inpaint_glare, load_pair

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cnn_input(image: np.ndarray, size: int, normalize: bool = True) -> torch.Tensor:
    resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR).astype("float32") / 255.0
    if normalize:
        resized = (resized - MEAN) / STD
    return torch.from_numpy(resized.transpose(2, 0, 1).copy())


class CnnDataset(Dataset):
    def __init__(
        self,
        rows,
        roots,
        size: int,
        augmentation: str,
        use_inpaint_glare: bool = False,
        normalize: bool = True,
    ):
        self.rows = list(rows.itertuples(index=False))
        self.roots = roots
        self.size = size
        self.augmentation = augmentation
        self.use_inpaint_glare = bool(use_inpaint_glare)
        self.normalize = bool(normalize)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        image, mask = load_pair(self.rows[index], self.roots)
        if self.use_inpaint_glare:
            image = inpaint_glare(image)
        rng = np.random.default_rng(random.getrandbits(64))
        image, mask = augment(image, mask, self.augmentation, rng)
        target = cv2.resize(mask.astype("uint8"), (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        return cnn_input(image, self.size, normalize=self.normalize), torch.from_numpy(target[None].astype("float32"))


def build_cnn(config: dict, pretrained: bool = True):
    import segmentation_models_pytorch as smp

    architecture = {
        "unet": smp.Unet,
        "unetpp": smp.UnetPlusPlus,
        "deeplabv3plus": smp.DeepLabV3Plus,
        "segformer": smp.Segformer,
    }
    arch = config["arch"]
    if arch not in architecture:
        raise ValueError(f"Unknown architecture: {arch}")
    return architecture[arch](
        encoder_name=config["encoder"],
        encoder_weights=config["weights"] if pretrained else None,
        in_channels=3,
        classes=1,
    )


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor, name: str = "bce_dice") -> torch.Tensor:
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    if name == "boundary":
        weights = 1.0 + 4.0 * (F.avg_pool2d(target, 15, 1, 7, count_include_pad=False) - target).abs()
    elif name == "bce_dice":
        weights = torch.ones_like(target)
    else:
        raise ValueError(f"Unknown loss {name}")
    probability = logits.sigmoid()
    dims = (1, 2, 3)
    intersection = (weights * probability * target).sum(dims)
    total = (weights * (probability + target)).sum(dims)
    return ((weights * bce).sum(dims) / weights.sum(dims) + 1.0 - (2.0 * intersection + 1.0) / (total + 1.0)).mean()


class CnnPredictor:
    def __init__(self, checkpoint, device):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.config = state["config"]
        self.model = build_cnn(self.config, pretrained=False).to(device)
        self.model.load_state_dict(state["model"])
        self.model.eval()
        self.device = device

    @torch.inference_mode()
    def __call__(self, image: np.ndarray, tta: bool | str = False) -> np.ndarray:
        source = inpaint_glare(image) if self.config.get("inpaint_glare", False) else image
        norm = bool(self.config.get("normalize", True))
        x = cnn_input(source, self.config["size"], normalize=norm).unsqueeze(0).to(self.device)
        logits = self.model(x)
        if tta is False or tta is None or tta == "none":
            prediction = logits.sigmoid()
        elif tta is True or tta == "flip":
            views = [logits.sigmoid()]
            for dims in [(-1,), (-2,)]:
                views.append(self.model(x.flip(dims)).sigmoid().flip(dims))
            prediction = torch.stack(views).mean(dim=0)
        elif tta == "d4":
            views = [logits.sigmoid()]
            for dims in [(-1,), (-2,), (-2, -1)]:
                views.append(self.model(x.flip(dims)).sigmoid().flip(dims))
            prediction = torch.stack(views).mean(dim=0)
        elif tta == "glare":
            cleaned = inpaint_glare(image)
            x_clean = cnn_input(cleaned, self.config["size"], normalize=norm).unsqueeze(0).to(self.device)
            views = [logits.sigmoid(), self.model(x_clean).sigmoid()]
            for dims in [(-1,), (-2,)]:
                views.append(self.model(x.flip(dims)).sigmoid().flip(dims))
            prediction = torch.stack(views).mean(dim=0)
        else:
            raise ValueError(f"Unknown TTA mode: {tta}")
        return F.interpolate(prediction, image.shape[:2], mode="bilinear", align_corners=False)[0, 0].cpu().numpy()
