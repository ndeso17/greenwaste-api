"""Aggregate statistics endpoints."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_session, get_stats_service
from app.schemas.stats import StatsSummary, TimeseriesResponse
from app.services.stats import StatsService

router = APIRouter(prefix="/stats", tags=["statistics"])

Period = Literal["today", "24h", "7d", "30d", "all"]
Bucket = Literal["hour", "day"]


@router.get("/summary", response_model=StatsSummary)
async def stats_summary(
    period: Period = Query(default="today"),
    session: AsyncSession = Depends(get_session),
    service: StatsService = Depends(get_stats_service),
) -> StatsSummary:
    return await service.summary(session, period=period)


@router.get("/timeseries", response_model=TimeseriesResponse)
async def stats_timeseries(
    period: Period = Query(default="24h"),
    bucket: Bucket = Query(default="hour"),
    session: AsyncSession = Depends(get_session),
    service: StatsService = Depends(get_stats_service),
) -> TimeseriesResponse:
    return await service.timeseries(session, period=period, bucket=bucket)
