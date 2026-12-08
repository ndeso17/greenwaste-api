"""Schema for GET /meta (model and class contract discovery)."""

from __future__ import annotations

from pydantic import BaseModel

from app.domain import WasteCategory
from app.schemas.common import ModelInfo


class CategoryInfo(BaseModel):
    category: WasteCategory
    english_name: str
    color: str
    servo_target_angle: int


class ClassInfo(BaseModel):
    index: int
    name: str
    category: WasteCategory
    english_name: str


class MetaResponse(BaseModel):
    name: str
    version: str
    environment: str
    model: ModelInfo
    classes: list[ClassInfo]
    categories: list[CategoryInfo]
