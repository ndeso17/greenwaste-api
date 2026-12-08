"""Inference and detection-history endpoints."""

from __future__ import annotations

import base64
import binascii
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_app_settings, get_detection_service, get_session
from app.core.config import Settings
from app.core.errors import ImageValidationError, PayloadTooLargeError
from app.domain import WasteCategory
from app.schemas.detection import DetectionListResponse, DetectionResponse
from app.services.detection import DetectionService
from app.services.image import decode_image_bytes, read_upload_limited

router = APIRouter(prefix="/detections", tags=["detections"])


class Base64DetectionRequest(BaseModel):
    image_base64: str = Field(min_length=1, description="Raw base64 or data URL")
    filename: str | None = Field(default=None, max_length=255)
    save: bool = True
    return_masks: bool | None = None


def _to_naive_utc(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value
    return value.astimezone(UTC).replace(tzinfo=None)


@router.post(
    "",
    response_model=DetectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Run detection + classification on an uploaded image",
)
async def create_detection(
    request: Request,
    file: UploadFile = File(...),
    save: bool = Query(default=True),
    return_masks: bool | None = Query(default=None),
    source: str = Query(default="upload", max_length=20),
    settings: Settings = Depends(get_app_settings),
    service: DetectionService = Depends(get_detection_service),
) -> DetectionResponse:
    data = await read_upload_limited(file, settings.max_upload_bytes)
    image = decode_image_bytes(data, settings.max_image_dimension)
    masks = settings.return_masks_default if return_masks is None else return_masks
    return await service.run(
        image,
        session_factory=request.app.state.session_factory,
        source=source,
        filename=file.filename,
        return_masks=masks,
        save=save,
    )


@router.post(
    "/base64",
    response_model=DetectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Run detection + classification on a base64 image",
)
async def create_detection_base64(
    request: Request,
    payload: Base64DetectionRequest,
    settings: Settings = Depends(get_app_settings),
    service: DetectionService = Depends(get_detection_service),
) -> DetectionResponse:
    raw = payload.image_base64
    if "," in raw and raw.strip().lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ImageValidationError("image_base64 is not valid base64") from exc

    if len(data) > settings.max_upload_bytes:
        raise PayloadTooLargeError(f"Image exceeds the {settings.max_upload_mb} MB upload limit")

    image = decode_image_bytes(data, settings.max_image_dimension)
    masks = settings.return_masks_default if payload.return_masks is None else payload.return_masks
    return await service.run(
        image,
        session_factory=request.app.state.session_factory,
        source="upload",
        filename=payload.filename,
        return_masks=masks,
        save=payload.save,
    )


@router.get(
    "",
    response_model=DetectionListResponse,
    summary="List detection runs (newest first)",
)
async def list_detections(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    category: WasteCategory | None = Query(default=None),
    since: datetime | None = Query(default=None),
    until: datetime | None = Query(default=None),
    session: AsyncSession = Depends(get_session),
    service: DetectionService = Depends(get_detection_service),
) -> DetectionListResponse:
    return await service.list_runs(
        session,
        limit=limit,
        offset=offset,
        category=category,
        since=_to_naive_utc(since),
        until=_to_naive_utc(until),
    )


@router.get(
    "/{run_id}",
    response_model=DetectionResponse,
    summary="Get one detection run",
)
async def get_detection(
    run_id: str,
    session: AsyncSession = Depends(get_session),
    service: DetectionService = Depends(get_detection_service),
) -> DetectionResponse:
    return await service.get_run(session, run_id)


@router.delete(
    "/{run_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a detection run",
)
async def delete_detection(
    run_id: str,
    session: AsyncSession = Depends(get_session),
    service: DetectionService = Depends(get_detection_service),
) -> None:
    await service.delete_run(session, run_id)
