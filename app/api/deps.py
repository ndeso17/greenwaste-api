"""FastAPI dependencies shared across routers."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import Header, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import UnauthorizedError
from app.ml.factory import InferenceEngine
from app.services.detection import DetectionService
from app.services.review import ReviewService
from app.services.stats import StatsService


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_inference_engine(request: Request) -> InferenceEngine:
    return request.app.state.inference_engine


def get_detection_service(request: Request) -> DetectionService:
    return request.app.state.detection_service


def get_stats_service(request: Request) -> StatsService:
    return request.app.state.stats_service


def get_review_service(request: Request) -> ReviewService:
    return request.app.state.review_service


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    session_factory = request.app.state.session_factory
    async with session_factory() as session:
        yield session


async def require_admin(
    request: Request,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> None:
    settings: Settings = request.app.state.settings
    if settings.admin_api_key and x_admin_key != settings.admin_api_key:
        raise UnauthorizedError()
