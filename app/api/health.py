"""Liveness and readiness probes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_session
from app.core.errors import ModelNotReadyError

router = APIRouter(tags=["health"])


@router.get("/health/live", summary="Process is alive")
async def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready", summary="Database and inference engine are usable")
async def ready(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> dict[str, object]:
    info = request.app.state.inference_engine.info()
    if not info.detector_loaded:
        raise ModelNotReadyError("Detector is not loaded")

    try:
        await session.execute(text("SELECT 1"))
    except Exception as exc:  # pragma: no cover - depends on external DB failure
        raise ModelNotReadyError("Database is not ready") from exc

    return {
        "status": "ready",
        "backend": info.backend,
        "detector": info.detector,
        "classifier": info.classifier,
        "detector_loaded": info.detector_loaded,
        "classifier_loaded": info.classifier_loaded,
    }
