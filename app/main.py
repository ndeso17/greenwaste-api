"""FastAPI application factory and lifespan wiring."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import health, ws
from app.api.v1.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import AppError
from app.core.logging import configure_logging
from app.core.middleware import ConcurrencyLimitMiddleware, RequestContextMiddleware
from app.core.resources import apply_process_limits, export_thread_env
from app.db.base import create_db_engine, create_session_factory, init_db
from app.db.seed import seed_demo_reviews
from app.ml.classes import load_class_catalog
from app.ml.factory import build_inference_engine
from app.services.detection import DetectionService
from app.services.ip_camera import IpCameraService
from app.services.review import ReviewService
from app.services.stats import StatsService
from app.services.system import SystemService

logger = logging.getLogger(__name__)

DESCRIPTION = """
Backend for the GreenWaste smart waste sorting dashboard.

* **Detection**: YOLOv8 segmentation ONNX model (7 classes).
* **Classification**: ResNet18 ONNX classifier used to refine each detected crop.
* **Business API**: detection history, aggregate statistics, community reviews.
* **Live camera**: WebSocket endpoint at `/ws/detections`.
"""


def _make_lifespan(settings: Settings):
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        settings.ensure_directories()
        configure_logging(settings.log_level)
        export_thread_env(settings)
        apply_process_limits(settings)

        db_engine = create_db_engine(settings)
        session_factory = create_session_factory(db_engine)
        await init_db(db_engine)
        if settings.seed_demo_reviews:
            await seed_demo_reviews(session_factory)

        catalog = load_class_catalog(settings.resolved_class_config_path)
        inference_engine = build_inference_engine(settings, catalog)

        system_service = SystemService(settings)
        detection_service = DetectionService(settings, inference_engine, system_service)
        ip_camera_service = IpCameraService(
            settings, detection_service, system_service, session_factory
        )
        app.state.settings = settings
        app.state.catalog = catalog
        app.state.db_engine = db_engine
        app.state.session_factory = session_factory
        app.state.inference_engine = inference_engine
        app.state.system_service = system_service
        app.state.detection_service = detection_service
        app.state.ip_camera_service = ip_camera_service
        app.state.stats_service = StatsService(settings)
        app.state.review_service = ReviewService(settings)
        await system_service.start()
        await ip_camera_service.start()

        info = detection_service.model_info
        logger.info(
            "GreenWaste API ready: backend=%s detector=%s classifier=%s db=%s",
            info.backend,
            info.detector,
            info.classifier,
            settings.resolved_database_url,
        )

        try:
            yield
        finally:
            await ip_camera_service.stop()
            await system_service.stop()
            await db_engine.dispose()

    return lifespan


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description=DESCRIPTION,
        lifespan=_make_lifespan(settings),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    app.add_middleware(RequestContextMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-ID", "X-Process-Time-Ms"],
    )
    if settings.max_concurrency > 0:
        app.add_middleware(ConcurrencyLimitMiddleware, limit=settings.max_concurrency)

    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "code": "validation_error",
                    "message": "Request validation failed",
                    "details": jsonable_encoder(exc.errors()),
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_error",
                    "message": "Internal server error",
                    "request_id": getattr(request.state, "request_id", None),
                }
            },
        )

    app.include_router(health.router)
    app.include_router(api_router, prefix=settings.api_v1_prefix)
    app.include_router(ws.router)

    @app.get("/", tags=["system"], summary="Service metadata")
    async def root() -> dict[str, str]:
        return {
            "name": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
            "docs": "/docs",
            "health": "/health/live",
            "api": settings.api_v1_prefix,
        }

    return app


app = create_app()
