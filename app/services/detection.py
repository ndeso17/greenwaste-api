"""Detection orchestration: inference → persistence → response schema."""

from __future__ import annotations

import logging
from datetime import datetime
from uuid import uuid4

from PIL import Image
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings
from app.core.errors import NotFoundError
from app.core.time import utcnow
from app.db.models import DetectionObject, DetectionRun
from app.domain import WasteCategory
from app.ml.factory import InferenceEngine
from app.ml.types import ClassPrediction, InferenceOutput, ObjectPrediction
from app.schemas.common import ImageInfo, ModelInfo
from app.schemas.detection import (
    BoundingBox,
    DetectionListResponse,
    DetectionOut,
    DetectionResponse,
    PredictionInfo,
)
from app.services.image import encode_mask_png
from app.services.system import RecordedDetection, SystemService

logger = logging.getLogger(__name__)


def _prediction_schema(prediction: ClassPrediction) -> PredictionInfo:
    return PredictionInfo(
        name=prediction.name,
        confidence=round(float(prediction.confidence) * 100.0, 2),
    )


def _object_schema(
    obj: ObjectPrediction,
    *,
    object_id: str,
    include_mask: bool,
) -> DetectionOut:
    x, y, width, height = obj.bbox_percent
    mask_value = None
    if include_mask and obj.mask is not None:
        mask_value = encode_mask_png(obj.mask)

    return DetectionOut(
        id=object_id,
        category=obj.final.category,
        raw_class=obj.final.name,
        english_name=obj.final.english_name,
        confidence=round(float(obj.final.confidence) * 100.0, 2),
        bbox=BoundingBox(x=x, y=y, width=width, height=height),
        item_name=obj.final.english_name,
        detector=_prediction_schema(obj.detector),
        classifier=_prediction_schema(obj.classifier) if obj.classifier else None,
        mask_png_base64=mask_value,
    )


class DetectionService:
    def __init__(
        self,
        settings: Settings,
        engine: InferenceEngine,
        system_service: SystemService | None = None,
    ) -> None:
        self.settings = settings
        self.engine = engine
        self.system_service = system_service

    @property
    def model_info(self) -> ModelInfo:
        info = self.engine.info()
        return ModelInfo(
            backend=info.backend,
            detector=info.detector,
            classifier=info.classifier,
            detector_loaded=info.detector_loaded,
            classifier_loaded=info.classifier_loaded,
            detector_input_size=info.detector_input_size,
            classifier_input_size=info.classifier_input_size,
        )

    async def run(
        self,
        image: Image.Image,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        source: str,
        filename: str | None,
        return_masks: bool,
        save: bool,
    ) -> DetectionResponse:
        output: InferenceOutput = await run_in_threadpool(self.engine.predict, image, return_masks)
        run_id = str(uuid4())
        created_at = utcnow()

        object_ids = [str(uuid4()) for _ in output.objects]
        detections = [
            _object_schema(
                obj,
                object_id=object_ids[index],
                include_mask=return_masks,
            )
            for index, obj in enumerate(output.objects)
        ]

        if self.system_service is not None and output.objects:
            await self.system_service.record_detections(
                [
                    RecordedDetection(
                        id=object_ids[index],
                        category=obj.final.category,
                        english_name=obj.final.english_name,
                        confidence=float(obj.final.confidence) * 100.0,
                        bbox=obj.bbox_percent,
                        item_name=obj.final.english_name,
                        created_at=created_at,
                    )
                    for index, obj in enumerate(output.objects)
                ]
            )

        if save and self.settings.persist_detections:
            run = DetectionRun(
                id=run_id,
                created_at=created_at,
                source=source,
                filename=filename,
                image_width=image.width,
                image_height=image.height,
                latency_ms=output.latency_ms,
                detector_model=self.model_info.detector,
                classifier_model=self.model_info.classifier,
                detection_count=len(output.objects),
            )
            for index, obj in enumerate(output.objects):
                run.detections.append(
                    DetectionObject(
                        id=object_ids[index],
                        created_at=created_at,
                        category=obj.final.category.value,
                        raw_class=obj.final.name,
                        english_name=obj.final.english_name,
                        confidence=float(obj.final.confidence),
                        item_name=obj.final.english_name,
                        bbox_x=obj.bbox_percent[0],
                        bbox_y=obj.bbox_percent[1],
                        bbox_width=obj.bbox_percent[2],
                        bbox_height=obj.bbox_percent[3],
                        detector_class=obj.detector.name,
                        detector_confidence=float(obj.detector.confidence),
                        classifier_class=obj.classifier.name if obj.classifier else None,
                        classifier_confidence=(
                            float(obj.classifier.confidence) if obj.classifier else None
                        ),
                    )
                )

            async with session_factory() as session:
                session.add(run)
                await session.commit()

        return DetectionResponse(
            id=run_id,
            created_at=created_at,
            source=source,
            image=ImageInfo(filename=filename, width=image.width, height=image.height),
            detections=detections,
            model=self.model_info,
            latency_ms=round(output.latency_ms, 2),
        )

    async def list_runs(
        self,
        session: AsyncSession,
        *,
        limit: int,
        offset: int,
        category: WasteCategory | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
    ) -> DetectionListResponse:
        conditions = []
        if category is not None:
            conditions.append(
                DetectionRun.detections.any(DetectionObject.category == category.value)
            )
        if since is not None:
            conditions.append(DetectionRun.created_at >= since)
        if until is not None:
            conditions.append(DetectionRun.created_at <= until)

        statement = (
            select(DetectionRun)
            .where(*conditions)
            .order_by(DetectionRun.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        runs = list((await session.execute(statement)).scalars().all())

        count_statement = select(func.count(DetectionRun.id)).where(*conditions)
        total = int((await session.scalar(count_statement)) or 0)

        return DetectionListResponse(
            items=[self._run_schema(run) for run in runs],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def get_run(self, session: AsyncSession, run_id: str) -> DetectionResponse:
        run = await session.get(DetectionRun, run_id)
        if run is None:
            raise NotFoundError(f"Detection run {run_id} not found")
        return self._run_schema(run)

    async def delete_run(self, session: AsyncSession, run_id: str) -> None:
        run = await session.get(DetectionRun, run_id)
        if run is None:
            raise NotFoundError(f"Detection run {run_id} not found")
        await session.delete(run)
        await session.commit()

    def _run_schema(self, run: DetectionRun) -> DetectionResponse:
        model_info = self.model_info.model_copy(
            update={
                "detector": run.detector_model or self.model_info.detector,
                "classifier": run.classifier_model,
            }
        )
        detections: list[DetectionOut] = []
        for obj in run.detections:
            try:
                category = WasteCategory(obj.category)
            except ValueError:
                category = WasteCategory.ORGANIK
            detections.append(
                DetectionOut(
                    id=obj.id,
                    category=category,
                    raw_class=obj.raw_class,
                    english_name=obj.english_name,
                    confidence=round(float(obj.confidence) * 100.0, 2),
                    bbox=BoundingBox(
                        x=obj.bbox_x,
                        y=obj.bbox_y,
                        width=obj.bbox_width,
                        height=obj.bbox_height,
                    ),
                    item_name=obj.item_name,
                    detector=PredictionInfo(
                        name=obj.detector_class,
                        confidence=round(float(obj.detector_confidence) * 100.0, 2),
                    ),
                    classifier=(
                        PredictionInfo(
                            name=obj.classifier_class,
                            confidence=round(float(obj.classifier_confidence) * 100.0, 2),
                        )
                        if obj.classifier_class is not None
                        and obj.classifier_confidence is not None
                        else None
                    ),
                )
            )

        return DetectionResponse(
            id=run.id,
            created_at=run.created_at,
            source=run.source,
            image=ImageInfo(
                filename=run.filename,
                width=run.image_width,
                height=run.image_height,
            ),
            detections=detections,
            model=model_info,
            latency_ms=round(float(run.latency_ms), 2),
        )
