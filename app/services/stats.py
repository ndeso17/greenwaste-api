"""Aggregate statistics derived from persisted detections."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.time import utcnow
from app.db.models import DetectionObject, DetectionRun
from app.domain import CATEGORY_ORDER, WasteCategory
from app.schemas.stats import CategoryStat, StatsSummary, TimeseriesPoint, TimeseriesResponse

PERIODS = {"today", "24h", "7d", "30d", "all"}
BUCKETS = {"hour", "day"}


class StatsService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def _since(self, period: str, until: datetime) -> datetime | None:
        if period == "all":
            return None
        if period == "24h":
            return until - timedelta(hours=24)
        if period == "7d":
            return until - timedelta(days=7)
        if period == "30d":
            return until - timedelta(days=30)

        timezone = ZoneInfo(self.settings.timezone)
        now_local = until.replace(tzinfo=ZoneInfo("UTC")).astimezone(timezone)
        midnight_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        return midnight_local.astimezone(ZoneInfo("UTC")).replace(tzinfo=None)

    async def summary(self, session: AsyncSession, period: str = "today") -> StatsSummary:
        until = utcnow()
        since = self._since(period, until)
        run_conditions = [DetectionRun.created_at >= since] if since is not None else []

        row_statement = (
            select(
                DetectionObject.category,
                DetectionObject.confidence,
                DetectionRun.created_at,
            )
            .join(DetectionRun, DetectionObject.run_id == DetectionRun.id)
            .where(*run_conditions)
        )
        rows = list((await session.execute(row_statement)).all())

        total_runs = int(
            (await session.scalar(select(func.count(DetectionRun.id)).where(*run_conditions))) or 0
        )

        counts: dict[WasteCategory, int] = {category: 0 for category in CATEGORY_ORDER}
        confidence_sum: dict[WasteCategory, float] = {category: 0.0 for category in CATEGORY_ORDER}
        created_times: list[datetime] = []

        for category_value, confidence, created_at in rows:
            try:
                category = WasteCategory(category_value)
            except ValueError:
                continue
            counts[category] += 1
            confidence_sum[category] += float(confidence or 0.0)
            created_times.append(created_at)

        total = sum(counts.values())
        categories: list[CategoryStat] = []
        for category in CATEGORY_ORDER:
            count = counts[category]
            average = (confidence_sum[category] / count * 100.0) if count else 0.0
            categories.append(
                CategoryStat(
                    category=category,
                    count=count,
                    percentage=round(count / total * 100.0, 2) if total else 0.0,
                    average_confidence=round(average, 2),
                )
            )

        dominant = max(CATEGORY_ORDER, key=lambda item: counts[item]) if total else None
        dominant_percentage = round(counts[dominant] / total * 100.0, 2) if dominant else 0.0

        effective_since = since or (min(created_times) if created_times else until)
        hours = max((until - effective_since).total_seconds() / 3600.0, 1.0 / 60.0)
        overall_average = round(sum(confidence_sum.values()) / total * 100.0, 2) if total else 0.0

        return StatsSummary(
            period=period,
            since=since,
            until=until,
            total_objects=total,
            total_runs=total_runs,
            average_confidence=overall_average,
            throughput_per_hour=round(total / hours, 2),
            dominant_category=dominant,
            dominant_percentage=dominant_percentage,
            categories=categories,
        )

    async def timeseries(
        self,
        session: AsyncSession,
        period: str = "24h",
        bucket: str = "hour",
    ) -> TimeseriesResponse:
        until = utcnow()
        since = self._since(period, until)
        conditions = [DetectionRun.created_at >= since] if since is not None else []

        statement = (
            select(DetectionRun.created_at, DetectionObject.category)
            .join(DetectionRun, DetectionObject.run_id == DetectionRun.id)
            .where(*conditions)
            .order_by(DetectionRun.created_at)
        )
        rows = list((await session.execute(statement)).all())

        buckets: dict[datetime, dict[WasteCategory, int]] = {}
        for created_at, category_value in rows:
            try:
                category = WasteCategory(category_value)
            except ValueError:
                continue
            if bucket == "day":
                key = created_at.replace(hour=0, minute=0, second=0, microsecond=0)
            else:
                key = created_at.replace(minute=0, second=0, microsecond=0)
            point = buckets.setdefault(key, {item: 0 for item in CATEGORY_ORDER})
            point[category] += 1

        points = [
            TimeseriesPoint(
                bucket_start=key,
                total=sum(values.values()),
                categories=values,
            )
            for key, values in sorted(buckets.items())
        ]
        return TimeseriesResponse(period=period, bucket=bucket, points=points)
