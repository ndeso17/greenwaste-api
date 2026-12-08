"""Aggregate API v1 router."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import detections, meta, reviews, stats

api_router = APIRouter()
api_router.include_router(meta.router)
api_router.include_router(detections.router)
api_router.include_router(stats.router)
api_router.include_router(reviews.router)
