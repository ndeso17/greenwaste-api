"""SQLAlchemy models for detection history and community reviews."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.core.time import utcnow
from app.db.base import Base


def _uuid() -> str:
    return str(uuid4())


class DetectionRun(Base):
    """One inference request (an uploaded image or one live-camera frame)."""

    __tablename__ = "detection_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    source: Mapped[str] = mapped_column(String(20), default="upload")
    filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    image_width: Mapped[int] = mapped_column(Integer, default=0)
    image_height: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    detector_model: Mapped[str] = mapped_column(String(255), default="")
    classifier_model: Mapped[str | None] = mapped_column(String(255), nullable=True)
    detection_count: Mapped[int] = mapped_column(Integer, default=0)

    detections: Mapped[list[DetectionObject]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        lazy="selectin",
        order_by="DetectionObject.confidence.desc()",
    )


class DetectionObject(Base):
    """One detected object inside a DetectionRun."""

    __tablename__ = "detection_objects"
    __table_args__ = (
        Index("ix_detection_objects_category", "category"),
        Index("ix_detection_objects_run_id", "run_id"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    run_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("detection_runs.id", ondelete="CASCADE"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)

    category: Mapped[str] = mapped_column(String(20))
    raw_class: Mapped[str] = mapped_column(String(50))
    english_name: Mapped[str] = mapped_column(String(80))
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    item_name: Mapped[str] = mapped_column(String(120), default="")

    bbox_x: Mapped[float] = mapped_column(Float, default=0.0)
    bbox_y: Mapped[float] = mapped_column(Float, default=0.0)
    bbox_width: Mapped[float] = mapped_column(Float, default=0.0)
    bbox_height: Mapped[float] = mapped_column(Float, default=0.0)

    detector_class: Mapped[str] = mapped_column(String(50), default="")
    detector_confidence: Mapped[float] = mapped_column(Float, default=0.0)
    classifier_class: Mapped[str | None] = mapped_column(String(50), nullable=True)
    classifier_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)

    run: Mapped[DetectionRun] = relationship(back_populates="detections")


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_uuid)
    name: Mapped[str] = mapped_column(String(80))
    rating: Mapped[int] = mapped_column(Integer)
    message: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)
    admin_reply_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    admin_reply_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
