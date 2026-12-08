"""Optional demo seed data for a fresh local database."""

from __future__ import annotations

import logging
from datetime import timedelta

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.time import utcnow
from app.db.models import Review

logger = logging.getLogger(__name__)

DEMO_REVIEWS: tuple[dict[str, object], ...] = (
    {
        "name": "Bu Siti - RT 02",
        "rating": 5,
        "message": (
            "Alhamdulillah sangat membantu ibu-ibu pas kerja bakti! Sekarang tidak "
            "bingung lagi memisahkan botol plastik sama sisa sayur."
        ),
        "hours_ago": 2,
    },
    {
        "name": "Bu Rahma - Kader PKK RW 01",
        "rating": 5,
        "message": (
            "Tampilannya gampang dibaca dari HP. Kalau tong plastik sudah penuh, "
            "kami bisa langsung tahu dan lapor ke petugas."
        ),
        "hours_ago": 20,
        "reply": (
            "Terima kasih Bu Rahma! Petugas kami siap langsung mengosongkan begitu "
            "indikator tong berwarna merah."
        ),
        "reply_hours_ago": 19,
    },
    {
        "name": "Pak Hendra - Bank Sampah Desa",
        "rating": 4,
        "message": (
            "Pemilahannya cepat dan rapi. Semoga nanti bisa ditambah satu unit lagi "
            "di pos ronda sebelah timur."
        ),
        "hours_ago": 48,
    },
)


async def seed_demo_reviews(
    session_factory: async_sessionmaker[AsyncSession],
) -> None:
    async with session_factory() as session:
        existing = int((await session.scalar(select(func.count(Review.id)))) or 0)
        if existing:
            return

        now = utcnow()
        for item in DEMO_REVIEWS:
            created_at = now - timedelta(hours=float(item["hours_ago"]))
            reply = item.get("reply")
            reply_at = (
                now - timedelta(hours=float(item["reply_hours_ago"]))
                if item.get("reply_hours_ago") is not None
                else None
            )
            session.add(
                Review(
                    name=str(item["name"]),
                    rating=int(item["rating"]),
                    message=str(item["message"]),
                    created_at=created_at,
                    admin_reply_message=str(reply) if reply else None,
                    admin_reply_at=reply_at,
                )
            )
        await session.commit()
        logger.info("Seeded %d demo reviews", len(DEMO_REVIEWS))
