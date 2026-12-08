"""Common response schemas."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, Field, PlainSerializer

from app.core.time import to_utc_iso

UTCDateTime = Annotated[datetime, PlainSerializer(to_utc_iso, return_type=str)]


class ImageInfo(BaseModel):
    filename: str | None = None
    width: int = Field(ge=0)
    height: int = Field(ge=0)


class ModelInfo(BaseModel):
    backend: str
    detector: str
    classifier: str | None = None
    detector_loaded: bool
    classifier_loaded: bool
    detector_input_size: int
    classifier_input_size: int | None = None


class ErrorBody(BaseModel):
    code: str
    message: str
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
