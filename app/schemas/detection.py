"""Schemas for inference and detection history."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.domain import WasteCategory
from app.schemas.common import ImageInfo, ModelInfo, UTCDateTime


class BoundingBox(BaseModel):
    x: float = Field(ge=0, le=100, description="Left edge, percentage of image width")
    y: float = Field(ge=0, le=100, description="Top edge, percentage of image height")
    width: float = Field(ge=0, le=100)
    height: float = Field(ge=0, le=100)


class PredictionInfo(BaseModel):
    name: str
    confidence: float = Field(ge=0, le=100)


class DetectionOut(BaseModel):
    id: str | None = None
    category: WasteCategory
    raw_class: str
    english_name: str
    confidence: float = Field(ge=0, le=100)
    bbox: BoundingBox
    item_name: str = ""
    detector: PredictionInfo
    classifier: PredictionInfo | None = None
    mask_png_base64: str | None = None


class DetectionResponse(BaseModel):
    id: str
    created_at: UTCDateTime
    source: str
    image: ImageInfo
    detections: list[DetectionOut]
    model: ModelInfo
    latency_ms: float


class DetectionListResponse(BaseModel):
    items: list[DetectionResponse]
    total: int
    limit: int
    offset: int
