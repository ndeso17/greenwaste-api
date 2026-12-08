"""Model/class discovery for the frontend."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request

from app.api.deps import get_app_settings, get_detection_service
from app.core.config import Settings
from app.domain import CATEGORY_METADATA
from app.schemas.meta import CategoryInfo, ClassInfo, MetaResponse
from app.services.detection import DetectionService

router = APIRouter(tags=["meta"])


@router.get("/meta", response_model=MetaResponse)
async def get_meta(
    request: Request,
    settings: Settings = Depends(get_app_settings),
    service: DetectionService = Depends(get_detection_service),
) -> MetaResponse:
    catalog = request.app.state.catalog
    return MetaResponse(
        name=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
        model=service.model_info,
        classes=[
            ClassInfo(
                index=spec.index,
                name=spec.name,
                category=spec.category,
                english_name=spec.english_name,
            )
            for spec in catalog.specs
        ],
        categories=[
            CategoryInfo(
                category=meta.category,
                english_name=meta.english_name,
                color=meta.color,
                servo_target_angle=meta.servo_target_angle,
            )
            for meta in CATEGORY_METADATA.values()
        ],
    )
