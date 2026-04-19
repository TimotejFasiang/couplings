"""Shared helpers: I/O, seeding, image preprocessing, bbox math."""
from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np


IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def iter_image_files(root: Path) -> Iterable[Path]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            yield p


def read_image_gray_to_3ch(path: Path | str, use_clahe: bool = False,
                           clahe_clip: float = 2.0,
                           clahe_grid: int = 8) -> np.ndarray:
    """Read image as grayscale and replicate into 3 channels."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    if use_clahe:
        clahe = cv2.createCLAHE(clipLimit=clahe_clip,
                                tileGridSize=(clahe_grid, clahe_grid))
        img = clahe.apply(img)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def polygon_to_bbox(points: Sequence[Sequence[float]]) -> tuple[float, float, float, float]:
    """Return axis-aligned (x1, y1, x2, y2) from polygon points."""
    arr = np.asarray(points, dtype=float)
    x1, y1 = arr[:, 0].min(), arr[:, 1].min()
    x2, y2 = arr[:, 0].max(), arr[:, 1].max()
    return float(x1), float(y1), float(x2), float(y2)


def bbox_to_yolo(x1: float, y1: float, x2: float, y2: float,
                 img_w: int, img_h: int) -> tuple[float, float, float, float]:
    """Convert absolute xyxy to YOLO normalized (cx, cy, w, h), clipped to [0,1]."""
    x1 = max(0.0, min(x1, img_w))
    x2 = max(0.0, min(x2, img_w))
    y1 = max(0.0, min(y1, img_h))
    y2 = max(0.0, min(y2, img_h))
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return cx, cy, w, h


def ensure_dir(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
