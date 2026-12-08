"""Schemas for aggregate statistics."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.domain import WasteCategory
from app.schemas.common import UTCDateTime


class CategoryStat(BaseModel):
    category: WasteCategory
    count: int
    percentage: float = Field(ge=0, le=100)
    average_confidence: float = Field(ge=0, le=100)


class StatsSummary(BaseModel):
    period: str
    since: UTCDateTime | None = None
    until: UTCDateTime
    total_objects: int
    total_runs: int
    average_confidence: float = Field(ge=0, le=100)
    throughput_per_hour: float
    dominant_category: WasteCategory | None = None
    dominant_percentage: float = Field(ge=0, le=100)
    categories: list[CategoryStat]


class TimeseriesPoint(BaseModel):
    bucket_start: UTCDateTime
    total: int
    categories: dict[WasteCategory, int]


class TimeseriesResponse(BaseModel):
    period: str
    bucket: str
    points: list[TimeseriesPoint]
