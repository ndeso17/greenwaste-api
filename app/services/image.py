"""Image upload validation and encoding helpers."""

from __future__ import annotations

import base64
import io

import numpy as np
from fastapi import UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.errors import ImageValidationError, PayloadTooLargeError, UnsupportedMediaTypeError

ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "application/octet-stream",
}


async def read_upload_limited(upload: UploadFile, max_bytes: int) -> bytes:
    if upload.content_type and upload.content_type.lower() not in ALLOWED_CONTENT_TYPES:
        raise UnsupportedMediaTypeError(
            f"Unsupported content type {upload.content_type!r}; use JPEG, PNG, WEBP or BMP"
        )

    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise PayloadTooLargeError(
                f"Image exceeds the {max_bytes // (1024 * 1024)} MB upload limit"
            )
        chunks.append(chunk)

    if total == 0:
        raise ImageValidationError("Uploaded image is empty")
    return b"".join(chunks)


def decode_image_bytes(data: bytes, max_dimension: int) -> Image.Image:
    if not data:
        raise ImageValidationError("Uploaded image is empty")

    try:
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()

        image = Image.open(io.BytesIO(data))
        image.load()
        image = ImageOps.exif_transpose(image)
        image = image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError) as exc:
        raise ImageValidationError("The uploaded file is not a valid image") from exc

    if min(image.size) < 8:
        raise ImageValidationError("Image is too small (minimum 8x8 pixels)")
    if max(image.size) > max_dimension:
        raise ImageValidationError(f"Image is too large (maximum dimension is {max_dimension} px)")
    return image


def encode_mask_png(mask: np.ndarray) -> str:
    binary = np.where(mask, 255, 0).astype(np.uint8)
    image = Image.fromarray(binary, mode="L")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")
