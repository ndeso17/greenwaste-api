"""Community review endpoints (used by the public/admin UI on feat/ui-pkk)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_review_service, get_session, require_admin
from app.schemas.review import ReviewCreate, ReviewListResponse, ReviewOut, ReviewReply
from app.services.review import ReviewService

router = APIRouter(prefix="/reviews", tags=["reviews"])


@router.get("", response_model=ReviewListResponse)
async def list_reviews(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: AsyncSession = Depends(get_session),
    service: ReviewService = Depends(get_review_service),
) -> ReviewListResponse:
    return await service.list(session, limit=limit, offset=offset)


@router.post("", response_model=ReviewOut, status_code=status.HTTP_201_CREATED)
async def create_review(
    payload: ReviewCreate,
    session: AsyncSession = Depends(get_session),
    service: ReviewService = Depends(get_review_service),
) -> ReviewOut:
    return await service.create(session, payload)


@router.get("/{review_id}", response_model=ReviewOut)
async def get_review(
    review_id: str,
    session: AsyncSession = Depends(get_session),
    service: ReviewService = Depends(get_review_service),
) -> ReviewOut:
    return await service.get(session, review_id)


@router.post(
    "/{review_id}/reply",
    response_model=ReviewOut,
    dependencies=[Depends(require_admin)],
)
async def reply_review(
    review_id: str,
    payload: ReviewReply,
    session: AsyncSession = Depends(get_session),
    service: ReviewService = Depends(get_review_service),
) -> ReviewOut:
    return await service.reply(session, review_id, payload)


@router.delete(
    "/{review_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_admin)],
)
async def delete_review(
    review_id: str,
    session: AsyncSession = Depends(get_session),
    service: ReviewService = Depends(get_review_service),
) -> None:
    await service.delete(session, review_id)
