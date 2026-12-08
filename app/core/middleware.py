"""Request correlation + timing + load-limiting middleware."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger(__name__)


class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id
        started = time.perf_counter()

        response = await call_next(request)

        elapsed_ms = (time.perf_counter() - started) * 1000
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.1f}"
        logger.info(
            "%s %s -> %s (%.1f ms) rid=%s",
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
            request_id,
        )
        return response


class ConcurrencyLimitMiddleware(BaseHTTPMiddleware):
    """Cap in-flight HTTP requests so CPU/RAM peaks stay bounded.

    Requests beyond the limit wait instead of failing, which applies natural
    backpressure to the dashboard's polling clients.
    """

    def __init__(self, app, limit: int) -> None:
        super().__init__(app)
        self.limit = max(1, limit)
        self._semaphore: asyncio.Semaphore | None = None

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if self._semaphore is None:
            # Created lazily inside the running loop.
            self._semaphore = asyncio.Semaphore(self.limit)
        async with self._semaphore:
            return await call_next(request)

