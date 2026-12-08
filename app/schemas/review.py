"""Schemas for community reviews."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from app.schemas.common import UTCDateTime


def _clean_text(value: str) -> str:
    return " ".join(value.replace("\x00", "").split())


class ReviewCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    rating: int = Field(ge=1, le=5)
    message: str = Field(min_length=1, max_length=2000)

    @field_validator("name", "message")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = _clean_text(value)
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned


class ReviewReply(BaseModel):
    message: str = Field(min_length=1, max_length=2000)

    @field_validator("message")
    @classmethod
    def _strip(cls, value: str) -> str:
        cleaned = _clean_text(value)
        if not cleaned:
            raise ValueError("must not be blank")
        return cleaned


class ReviewOut(BaseModel):
    id: str
    name: str
    rating: int
    message: str
    created_at: UTCDateTime
    admin_reply_message: str | None = None
    admin_reply_at: UTCDateTime | None = None


class ReviewListResponse(BaseModel):
    items: list[ReviewOut]
    total: int
    limit: int
    offset: int
