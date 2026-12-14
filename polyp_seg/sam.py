"""Prompt generation (multi-component, bidirectional jitter) and SAM / MedSAM / SAM 2 adapters."""

from __future__ import annotations

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
from scipy import ndimage as ndi
import torch
import torch.nn.functional as F

from .data import file_hash

CONNECTIVITY = np.ones((3, 3), dtype=bool)


def _box_from_coords(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    shape: tuple[int, int],
    pad: float = 0.0,
    rng: np.random.Generator | None = None,
    bidirectional: bool = False,
) -> np.ndarray:
    height_img, width_img = shape
    width, height = max(1.0, float(x1 - x0)), max(1.0, float(y1 - y0))
    if rng is None:
        margins = np.full(4, pad, dtype=np.float64)
    elif bidirectional:
        margins = rng.uniform(-pad * 0.5, pad, 4)
    else:
        margins = rng.uniform(0.0, pad, 4)

    nx0 = max(0.0, min(width_img - 1.0, x0 - width * margins[0]))
    ny0 = max(0.0, min(height_img - 1.0, y0 - height * margins[1]))
    nx1 = max(0.0, min(float(width_img), x1 + width * margins[2]))
    ny1 = max(0.0, min(float(height_img), y1 + height * margins[3]))

    # Guarantee a valid non-degenerate box of at least 4x4 pixels (or image size).
    min_w = min(4.0, float(width_img))
    min_h = min(4.0, float(height_img))
    if nx1 - nx0 < min_w:
        cx = 0.5 * (nx0 + nx1)
        nx0 = max(0.0, min(width_img - min_w, cx - 0.5 * min_w))
        nx1 = nx0 + min_w
    if ny1 - ny0 < min_h:
        cy = 0.5 * (ny0 + ny1)
        ny0 = max(0.0, min(height_img - min_h, cy - 0.5 * min_h))
        ny1 = ny0 + min_h

    return np.array([nx0, ny0, nx1, ny1], dtype=np.float32)


def mask_box(
    mask: np.ndarray,
    pad: float = 0.0,
    rng: np.random.Generator | None = None,
    bidirectional: bool = False,
) -> np.ndarray | None:
    """Single bounding box around all foreground pixels (legacy / single-component helper)."""
    y, x = np.where(mask)
    if not len(x):
        return None
    return _box_from_coords(
        float(x.min()), float(y.min()), float(x.max() + 1), float(y.max() + 1),
        mask.shape, pad=pad, rng=rng, bidirectional=bidirectional,
    )


def mask_boxes(
    mask: np.ndarray,
    pad: float = 0.0,
    rng: np.random.Generator | None = None,
    bidirectional: bool = False,
    min_area_ratio: float = 0.0005,
) -> list[np.ndarray]:
    """Extract one bounding box per connected polyp component so multi-polyp frames do not merge."""
    if not np.any(mask):
        return []
    labels, count = ndi.label(mask, structure=CONNECTIVITY)
    if count <= 1:
        box = mask_box(mask, pad=pad, rng=rng, bidirectional=bidirectional)
        return [] if box is None else [box]

    areas = np.bincount(labels.ravel())
    min_pixels = max(4, round(min_area_ratio * mask.size))
    kept = [label for label in range(1, count + 1) if areas[label] >= min_pixels]
    if not kept:
        kept = [int(np.argmax(areas[1:]) + 1)]

    slices = ndi.find_objects(labels)
    boxes = []
    for label in kept:
        sy, sx = slices[label - 1]
        boxes.append(
            _box_from_coords(
                float(sx.start), float(sy.start), float(sx.stop), float(sy.stop),
                mask.shape, pad=pad, rng=rng, bidirectional=bidirectional,
            )
        )
    return boxes


def interior_point(mask: np.ndarray) -> np.ndarray | None:
    """Deepest interior point via L2 distance transform (padding treats image edge as background)."""
    distance = cv2.distanceTransform(np.pad(mask.astype("uint8"), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    if distance.max() <= 0:
        return None
    y, x = np.unravel_index(distance.argmax(), mask.shape)
    return np.array([[x, y]], dtype=np.float32)


def interior_points(mask: np.ndarray, min_area_ratio: float = 0.0005) -> list[np.ndarray]:
    """One deepest interior point per connected polyp component."""
    if not np.any(mask):
        return []
    labels, count = ndi.label(mask, structure=CONNECTIVITY)
    if count <= 1:
        pt = interior_point(mask)
        return [] if pt is None else [pt]
    areas = np.bincount(labels.ravel())
    min_pixels = max(4, round(min_area_ratio * mask.size))
    kept = [label for label in range(1, count + 1) if areas[label] >= min_pixels]
    if not kept:
        kept = [int(np.argmax(areas[1:]) + 1)]
    points = []
    for label in kept:
        pt = interior_point(labels == label)
        if pt is not None:
            points.append(pt)
    return points


def prob_to_sam_mask_input(
    probability: np.ndarray,
    transformed_size: tuple[int, int],
    img_size: int = 1024,
    low_res: int = 256,
) -> np.ndarray:
    """Convert an HxW probability map into SAM's 1x256x256 low-res logit mask prompt."""
    clipped = np.clip(probability.astype(np.float32), 1e-4, 1.0 - 1e-4)
    logits = np.log(clipped / (1.0 - clipped))
    height, width = transformed_size
    resized = cv2.resize(logits, (width, height), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((img_size, img_size), -10.0, dtype=np.float32)
    canvas[:height, :width] = resized
    down = cv2.resize(canvas, (low_res, low_res), interpolation=cv2.INTER_AREA)
    return down[None, :, :]


class SamAdapter:
    """Unified wrapper for Meta SAM v1 and MedSAM ViT-B with disk embedding cache and hflip support."""

    def __init__(self, checkpoint, device, model_type: str = "vit_b", family: str = "sam", cache=None):
        from segment_anything import sam_model_registry
        from segment_anything.utils.transforms import ResizeLongestSide

        if family not in {"sam", "medsam"}:
            raise ValueError(family)
        if family == "medsam" and model_type != "vit_b":
            raise ValueError("MedSAM uses vit_b")
        self.device, self.family = device, family
        self.model = sam_model_registry[model_type]()
        self.model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.model.to(device).eval().requires_grad_(False)
        self.size = self.model.image_encoder.img_size
        self.resize = ResizeLongestSide(self.size)
        self.base_hash = file_hash(checkpoint)
        self.cache = None if cache is None else Path(cache) / f"v1-{family}-{model_type}-{self.base_hash}"
        if self.cache is not None:
            self.cache.mkdir(parents=True, exist_ok=True)

    def transformed_size(self, shape: tuple[int, int]) -> tuple[int, int]:
        return (self.size, self.size) if self.family == "medsam" else self.resize.get_preprocess_shape(*shape, self.size)

    @torch.no_grad()
    def encode(self, image: np.ndarray, image_hash: str | None = None, hflip: bool = False) -> torch.Tensor:
        suffix = "_hflip" if hflip else ""
        cache_file = self.cache / f"{image_hash}{suffix}.pt" if self.cache is not None and image_hash else None
        if cache_file is not None and cache_file.exists():
            return torch.load(cache_file, map_location="cpu", weights_only=True).to(self.device).float()
        src = np.ascontiguousarray(image[:, ::-1]) if hflip else image
        if self.family == "medsam":
            from skimage.transform import resize

            square = resize(src, (self.size, self.size), order=3, preserve_range=True, anti_aliasing=True).astype("uint8").astype("float32")
            square = (square - square.min()) / max(square.max() - square.min(), 1e-8)
            tensor = torch.as_tensor(square, device=self.device).permute(2, 0, 1)
        else:
            resized = self.resize.apply_image(src)
            tensor = torch.as_tensor(resized, device=self.device).permute(2, 0, 1).contiguous()
            tensor = self.model.preprocess(tensor)
        embedding = self.model.image_encoder(tensor[None])
        if cache_file is not None:
            with NamedTemporaryFile(dir=self.cache, delete=False) as stream:
                tmp = Path(stream.name)
            try:
                torch.save(embedding.cpu().half(), tmp)
                os.replace(tmp, cache_file)
            finally:
                tmp.unlink(missing_ok=True)
            return embedding.half().float()
        return embedding

    def decode(
        self,
        embedding: torch.Tensor,
        shape: tuple[int, int],
        box: np.ndarray | None = None,
        point: np.ndarray | None = None,
        mask_input: np.ndarray | None = None,
        multiple: bool = False,
    ):
        if box is None and point is None and mask_input is None:
            raise ValueError("SAM requires at least a box, point, or mask prompt")
        if point is not None and self.family == "medsam":
            raise ValueError("Official MedSAM is evaluated with box prompts")
        height, width = self.transformed_size(shape)
        scale = np.array([width / shape[1], height / shape[0]], dtype=np.float32)
        boxes = None if box is None else torch.as_tensor((box.reshape(2, 2) * scale).reshape(1, 4), device=self.device)
        points = None
        if point is not None:
            points = (
                torch.as_tensor(point[None] * scale, device=self.device),
                torch.ones((1, len(point)), dtype=torch.int64, device=self.device),
            )
        masks = None
        if mask_input is not None:
            masks = torch.as_tensor(mask_input[None], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            sparse, dense = self.model.prompt_encoder(points=points, boxes=boxes, masks=masks)
        return self.model.mask_decoder(
            image_embeddings=embedding,
            image_pe=self.model.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multiple,
        )

    def restore(self, logits: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
        if self.family == "medsam":
            return F.interpolate(logits.sigmoid(), shape, mode="bilinear", align_corners=False)
        return self.model.postprocess_masks(logits, self.transformed_size(shape), shape).sigmoid()

    @torch.no_grad()
    def predict(
        self,
        image: np.ndarray,
        image_hash: str | None = None,
        box: np.ndarray | None = None,
        point: np.ndarray | None = None,
        mask_prob: np.ndarray | None = None,
    ) -> np.ndarray:
        if box is None and point is None and mask_prob is None:
            return np.zeros(image.shape[:2], dtype=np.float32)
        multiple = point is not None and box is None
        mask_in = (
            prob_to_sam_mask_input(mask_prob, self.transformed_size(image.shape[:2]), self.size)
            if mask_prob is not None
            else None
        )
        logits, quality = self.decode(self.encode(image, image_hash), image.shape[:2], box, point, mask_in, multiple)
        index = int(quality.argmax()) if multiple else 0
        return self.restore(logits[:, index : index + 1], image.shape[:2])[0, 0].cpu().numpy()

    @torch.no_grad()
    def predict_components(
        self,
        image: np.ndarray,
        image_hash: str | None = None,
        boxes: list[np.ndarray] | None = None,
        points: list[np.ndarray] | None = None,
        mask_prob: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run SAM per connected polyp component and merge probabilities via pixelwise maximum."""
        shape = image.shape[:2]
        if boxes is not None:
            if not boxes:
                return np.zeros(shape, dtype=np.float32)
            embedding = self.encode(image, image_hash)
            mask_in = (
                prob_to_sam_mask_input(mask_prob, self.transformed_size(shape), self.size)
                if mask_prob is not None
                else None
            )
            merged = np.zeros(shape, dtype=np.float32)
            for box in boxes:
                logits, _ = self.decode(embedding, shape, box=box, mask_input=mask_in, multiple=False)
                prob = self.restore(logits[:, :1], shape)[0, 0].cpu().numpy()
                merged = np.maximum(merged, prob)
            return merged
        if points is not None:
            if not points:
                return np.zeros(shape, dtype=np.float32)
            embedding = self.encode(image, image_hash)
            merged = np.zeros(shape, dtype=np.float32)
            for pt in points:
                logits, quality = self.decode(embedding, shape, point=pt, multiple=True)
                index = int(quality.argmax())
                prob = self.restore(logits[:, index : index + 1], shape)[0, 0].cpu().numpy()
                merged = np.maximum(merged, prob)
            return merged
        return np.zeros(shape, dtype=np.float32)

    def low_res_target(self, mask: np.ndarray, output_size: tuple[int, int]) -> torch.Tensor:
        height, width = self.transformed_size(mask.shape)
        target = torch.as_tensor(mask, device=self.device, dtype=torch.float32)[None, None]
        resized = F.interpolate(target, (height, width), mode="nearest")
        padded = F.pad(resized, (0, self.size - width, 0, self.size - height))
        return F.adaptive_avg_pool2d(padded, output_size)

    def load_decoder(self, path, manifest_hash: str) -> None:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if self.base_hash != state["base_hash"] or manifest_hash != state["manifest_hash"]:
            raise ValueError(f"Decoder {path} was trained with a different SAM checkpoint or manifest")
        self.model.mask_decoder.load_state_dict(state["model"])


class Sam2Adapter:
    """Wrapper for Meta SAM 2 / SAM 2.1 matching SamAdapter's probability-map interface."""

    def __init__(
        self,
        checkpoint,
        device,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
        cache=None,
    ):
        from sam2.build_sam import build_sam2
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        self.device = device
        self.family = "sam2"
        self.base_hash = file_hash(checkpoint)
        self.model = build_sam2(model_cfg, str(checkpoint), device=device)
        self.model.eval()
        self.predictor = SAM2ImagePredictor(self.model)

    @staticmethod
    def _logits_to_prob(logits: np.ndarray) -> np.ndarray:
        clipped = np.clip(logits.astype(np.float32), -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-clipped))

    @torch.inference_mode()
    def predict_components(
        self,
        image: np.ndarray,
        image_hash: str | None = None,
        boxes: list[np.ndarray] | None = None,
        points: list[np.ndarray] | None = None,
        mask_prob: np.ndarray | None = None,
    ) -> np.ndarray:
        shape = image.shape[:2]
        if (boxes is not None and not boxes) or (points is not None and not points):
            return np.zeros(shape, dtype=np.float32)

        self.predictor.set_image(image)
        mask_in = None
        if mask_prob is not None:
            clipped = np.clip(mask_prob.astype(np.float32), 1e-4, 1.0 - 1e-4)
            logits = np.log(clipped / (1.0 - clipped))
            mask_in = cv2.resize(logits, (256, 256), interpolation=cv2.INTER_AREA)[None, :, :]

        merged = np.zeros(shape, dtype=np.float32)
        if boxes is not None:
            for box in boxes:
                logits, scores, _ = self.predictor.predict(
                    box=box[None, :],
                    mask_input=mask_in,
                    multimask_output=False,
                    return_logits=True,
                )
                merged = np.maximum(merged, self._logits_to_prob(logits[0]))
            return merged
        if points is not None:
            for pt in points:
                labels = np.ones((len(pt),), dtype=np.int32)
                logits, scores, _ = self.predictor.predict(
                    point_coords=pt,
                    point_labels=labels,
                    multimask_output=True,
                    return_logits=True,
                )
                best = int(np.argmax(scores))
                merged = np.maximum(merged, self._logits_to_prob(logits[best]))
            return merged
        return merged

    @torch.inference_mode()
    def predict(
        self,
        image: np.ndarray,
        image_hash: str | None = None,
        box: np.ndarray | None = None,
        point: np.ndarray | None = None,
        mask_prob: np.ndarray | None = None,
    ) -> np.ndarray:
        if box is not None:
            return self.predict_components(image, image_hash, boxes=[box], mask_prob=mask_prob)
        if point is not None:
            return self.predict_components(image, image_hash, points=[point], mask_prob=mask_prob)
        return np.zeros(image.shape[:2], dtype=np.float32)
