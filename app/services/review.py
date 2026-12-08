"""Community review business logic."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.errors import NotFoundError
from app.core.time import utcnow
from app.db.models import Review
from app.schemas.review import ReviewCreate, ReviewListResponse, ReviewOut, ReviewReply


def _schema(review: Review) -> ReviewOut:
    return ReviewOut(
        id=review.id,
        name=review.name,
        rating=review.rating,
        message=review.message,
        created_at=review.created_at,
        admin_reply_message=review.admin_reply_message,
        admin_reply_at=review.admin_reply_at,
    )


class ReviewService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    async def list(self, session: AsyncSession, *, limit: int, offset: int) -> ReviewListResponse:
        limit = max(1, min(limit, self.settings.review_max_items))
        statement = select(Review).order_by(Review.created_at.desc()).limit(limit).offset(offset)
        reviews = list((await session.execute(statement)).scalars().all())
        total = int((await session.scalar(select(func.count(Review.id)))) or 0)
        return ReviewListResponse(
            items=[_schema(review) for review in reviews],
            total=total,
            limit=limit,
            offset=offset,
        )

    async def get(self, session: AsyncSession, review_id: str) -> ReviewOut:
        review = await session.get(Review, review_id)
        if review is None:
            raise NotFoundError(f"Review {review_id} not found")
        return _schema(review)

    async def create(self, session: AsyncSession, payload: ReviewCreate) -> ReviewOut:
        review = Review(
            name=payload.name,
            rating=payload.rating,
            message=payload.message,
            created_at=utcnow(),
        )
        session.add(review)
        await session.commit()
        return _schema(review)

    async def reply(self, session: AsyncSession, review_id: str, payload: ReviewReply) -> ReviewOut:
        review = await session.get(Review, review_id)
        if review is None:
            raise NotFoundError(f"Review {review_id} not found")
        review.admin_reply_message = payload.message
        review.admin_reply_at = utcnow()
        await session.commit()
        return _schema(review)

    async def delete(self, session: AsyncSession, review_id: str) -> None:
        review = await session.get(Review, review_id)
        if review is None:
            raise NotFoundError(f"Review {review_id} not found")
        await session.delete(review)
        await session.commit()
