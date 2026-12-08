"""Image preprocessing helpers (no OpenCV required)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox(
    image: Image.Image,
    size: int,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, int, int]:
    """Resize + pad an RGB image to a square YOLO input tensor.

    Returns ``(tensor, ratio, pad_x, pad_y)`` where ``tensor`` is
    ``float32[1, 3, size, size]`` normalized to 0..1.
    """

    if size <= 0:
        raise ValueError("Input size must be positive")
    if image.mode != "RGB":
        image = image.convert("RGB")

    original_width, original_height = image.size
    ratio = min(size / original_width, size / original_height)
    new_width = max(1, int(round(original_width * ratio)))
    new_height = max(1, int(round(original_height * ratio)))

    resized = image.resize((new_width, new_height), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), color=color)
    pad_x = (size - new_width) // 2
    pad_y = (size - new_height) // 2
    canvas.paste(resized, (pad_x, pad_y))

    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[None, ...]
    return np.ascontiguousarray(tensor), ratio, pad_x, pad_y


def classifier_batch(
    image: Image.Image,
    boxes: Sequence[tuple[float, float, float, float]],
    size: int,
    mean: np.ndarray = IMAGENET_MEAN,
    std: np.ndarray = IMAGENET_STD,
) -> tuple[np.ndarray, list[int]]:
    """Crop and normalize bounding boxes for a classification model.

    Returns ``(batch, valid_indices)``; invalid/empty boxes are skipped.
    """

    if image.mode != "RGB":
        image = image.convert("RGB")
    image_width, image_height = image.size

    crops: list[np.ndarray] = []
    valid_indices: list[int] = []
    for index, (x1, y1, x2, y2) in enumerate(boxes):
        left = max(0, min(image_width - 1, int(round(x1))))
        top = max(0, min(image_height - 1, int(round(y1))))
        right = max(left + 1, min(image_width, int(round(x2))))
        bottom = max(top + 1, min(image_height, int(round(y2))))
        if right - left < 2 or bottom - top < 2:
            continue

        crop = image.crop((left, top, right, bottom)).resize(
            (size, size), Image.Resampling.BILINEAR
        )
        array = np.asarray(crop, dtype=np.float32) / 255.0
        array = (array - mean) / std
        crops.append(np.transpose(array, (2, 0, 1)))
        valid_indices.append(index)

    if not crops:
        return np.empty((0, 3, size, size), dtype=np.float32), []

    return np.ascontiguousarray(np.stack(crops, axis=0), dtype=np.float32), valid_indices
