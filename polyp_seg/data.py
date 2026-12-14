"""Dataset scanning, split generation, image/mask I/O, glare inpainting, and augmentations."""

from __future__ import annotations

import hashlib
import itertools
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes

EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def file_hash(path: str | Path) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_rgb(path: str | Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unreadable image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_mask(path: str | Path) -> np.ndarray:
    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError(f"Unreadable mask: {path}")
    return gray >= (1 if gray.max() <= 1 else 128)


def inpaint_glare(
    image: np.ndarray,
    v_thresh: int = 232,
    s_thresh: int = 60,
    dilate_px: int = 2,
    radius: int = 3,
) -> np.ndarray:
    """Attenuate bright low-saturation endoscopic specular highlights via Telea inpainting."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    glare_mask = ((hsv[..., 2] > v_thresh) & (hsv[..., 1] < s_thresh)).astype(np.uint8) * 255
    if not glare_mask.any():
        return image
    if dilate_px > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
        glare_mask = cv2.dilate(glare_mask, kernel)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    cleaned = cv2.inpaint(bgr, glare_mask, radius, cv2.INPAINT_TELEA)
    return cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)


def indexed(directory: str | Path) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for path in sorted(Path(directory).rglob("*")):
        if path.is_file() and path.suffix.lower() in EXTENSIONS:
            stem = path.stem.lower()
            if stem in paths:
                raise ValueError(f"Repeated stem {stem} in {directory}")
            paths[stem] = path
    if not paths:
        raise ValueError(f"No images in {directory}")
    return paths


def image_hash(image: np.ndarray) -> str:
    return hashlib.sha256(str(image.shape).encode() + image.tobytes()).hexdigest()


def difference_hash(image: np.ndarray) -> str:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1]).tobytes().hex()


def scan(dataset: str, root: str | Path, images: str, masks: str) -> pd.DataFrame:
    root = Path(root)
    image_paths, mask_paths = indexed(root / images), indexed(root / masks)
    if image_paths.keys() != mask_paths.keys():
        raise ValueError(
            f"{dataset}: missing masks {sorted(image_paths.keys() - mask_paths.keys())[:8]}, "
            f"missing images {sorted(mask_paths.keys() - image_paths.keys())[:8]}"
        )
    rows = []
    for stem, path in image_paths.items():
        image, mask = read_rgb(path), read_mask(mask_paths[stem])
        if image.shape[:2] != mask.shape:
            raise ValueError(f"Image/mask size mismatch: {path}, {mask_paths[stem]}")
        _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype("uint8"), connectivity=8)
        height, width = mask.shape
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        edge = np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]]
        rows.append(
            dict(
                id=f"{dataset}:{stem}",
                dataset=dataset,
                image=path.relative_to(root).as_posix(),
                mask=mask_paths[stem].relative_to(root).as_posix(),
                width=width,
                height=height,
                area=float(mask.mean()),
                components=len(stats) - 1,
                largest_fraction=float(stats[1:, 4].max() / mask.sum()) if mask.any() else 0.0,
                hole_fraction=float((binary_fill_holes(mask) & ~mask).mean()),
                touches_edge=bool(edge.any()),
                glare=float(((hsv[..., 2] > 232) & (hsv[..., 1] < 60)).mean()),
                blur_score=float(cv2.Laplacian(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()),
                image_hash=image_hash(image),
                dhash=difference_hash(image),
                mask_hash=hashlib.sha256(mask.tobytes()).hexdigest(),
            )
        )
    return pd.DataFrame(rows)


def build_split(frame: pd.DataFrame, seed: int = 42, groups: dict | None = None) -> pd.DataFrame:
    """Keep 800 train images with nested subsets. Grouped splits can leave extras unused."""
    frame = frame.sort_values("id").reset_index(drop=True).copy()
    frame["split"], frame["train_rank"] = "external", 0
    frame["group"] = frame["id"] if groups is None else frame["id"].map(groups).fillna(frame["id"])
    kvasir = frame.loc[frame.dataset.eq("kvasir")]
    external = frame.loc[~frame.dataset.eq("kvasir")]
    if len(kvasir) != 1000:
        raise ValueError(f"Expected 1000 Kvasir-SEG pairs, got {len(kvasir)}")
    overlap = set(kvasir.image_hash) & set(external.image_hash)
    if overlap:
        raise ValueError(f"{len(overlap)} exact image overlaps between Kvasir and external")
    parent = {idx: idx for idx in kvasir.index}

    def find(idx):
        while parent[idx] != idx:
            idx = parent[idx]
        return idx

    for column in ["group", "image_hash"]:
        for indices in kvasir.groupby(column).groups.values():
            first, *rest = indices
            for idx in rest:
                parent[find(idx)] = find(first)
    clusters: dict[int, list[int]] = {}
    for idx in kvasir.index:
        clusters.setdefault(find(idx), []).append(idx)
    rng = np.random.default_rng(seed)
    ordered = [list(indices) for indices in clusters.values()]
    for _ in range(500):
        shuffled = [ordered[i] for i in rng.permutation(len(ordered))]
        val, test, train = [], [], []
        for indices in shuffled:
            if len(val) + len(indices) <= 100:
                val.extend(indices)
            elif len(test) + len(indices) <= 100:
                test.extend(indices)
            else:
                train.extend(indices)
        if len(train) >= 800 and min(len(val), len(test)) >= 90:
            break
    else:
        raise ValueError("Could not allocate grouped splits with at least 90 val/test and 800 train images")
    train = rng.permutation(train)
    frame.loc[kvasir.index, "group"] = [frame.at[find(idx), "id"] for idx in kvasir.index]
    frame.loc[kvasir.index, "split"] = "unused"
    frame.loc[val, "split"] = "val"
    frame.loc[test, "split"] = "test"
    frame.loc[train[:800], "split"] = "train"
    frame.loc[train[:800], "train_rank"] = np.arange(1, 801)
    return frame


def near_duplicates(frame: pd.DataFrame, max_distance: int = 4) -> pd.DataFrame:
    encoded = [(r.id, r.dataset, r.split, int(r.dhash, 16)) for r in frame.itertuples()]
    matches = []
    for a, b in itertools.combinations(encoded, 2):
        if a[1] == b[1] and a[1] != "kvasir":
            continue
        distance = (a[3] ^ b[3]).bit_count()
        if distance <= max_distance:
            matches.append((a[0], b[0], a[2], b[2], distance))
    return pd.DataFrame(matches, columns=["left", "right", "left_split", "right_split", "distance"])


def select(frame: pd.DataFrame, split: str, n: int = 800) -> pd.DataFrame:
    subset = frame.loc[frame.split.eq(split)]
    if split == "train":
        if not 1 <= n <= len(subset):
            raise ValueError(f"Requested {n} training images, available {len(subset)}")
        subset = subset.sort_values("train_rank").head(n)
    if subset.empty:
        raise ValueError(f"No rows for split {split}")
    return subset.reset_index(drop=True)


def load_pair(row, roots: dict[str, Path | str]) -> tuple[np.ndarray, np.ndarray]:
    fields = row._asdict() if hasattr(row, "_asdict") else row
    root = Path(roots[fields["dataset"]])
    return read_rgb(root / fields["image"]), read_mask(root / fields["mask"])


def augment(image: np.ndarray, mask: np.ndarray, mode: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    if mode not in {"none", "geo", "strong"}:
        raise ValueError(f"Unknown augmentation {mode}")
    if mode == "none":
        return image, mask
    for axis in (0, 1):
        if rng.random() < 0.5:
            image, mask = np.flip(image, axis), np.flip(mask, axis)
    image, mask = np.ascontiguousarray(image), np.ascontiguousarray(mask)
    if mode == "strong":
        height, width = mask.shape
        transform = cv2.getRotationMatrix2D((width / 2, height / 2), rng.uniform(-18, 18), rng.uniform(0.9, 1.12))
        candidate = cv2.warpAffine(mask.astype("uint8"), transform, (width, height), flags=cv2.INTER_NEAREST).astype(bool)
        if candidate.any() or not mask.any():
            image = cv2.warpAffine(image, transform, (width, height), borderMode=cv2.BORDER_CONSTANT)
            mask = candidate
        image = np.clip(image.astype("float32") * rng.uniform(0.78, 1.22) + rng.uniform(-16, 16), 0, 255).astype("uint8")
        if rng.random() < 0.2:
            image = cv2.GaussianBlur(image, (3, 3), 0)
    return image, mask
