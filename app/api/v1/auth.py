"""Admin PIN verification.

The PIN gate in the dashboard is authenticated on the server. Admin-only write
endpoints still accept ``X-Admin-Key`` when ``GREENWASTE_ADMIN_API_KEY`` is set.
"""

from __future__ import annotations

import secrets

from fastapi import APIRouter, Depends

from app.api.deps import get_app_settings
from app.core.config import Settings
from app.schemas.system import AdminPinRequest, AdminPinResponse

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/admin-pin", response_model=AdminPinResponse)
async def verify_admin_pin(
    payload: AdminPinRequest,
    settings: Settings = Depends(get_app_settings),
) -> AdminPinResponse:
    valid = secrets.compare_digest(payload.pin, settings.admin_pin)
    return AdminPinResponse(valid=valid)
