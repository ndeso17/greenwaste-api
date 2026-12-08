"""IP camera stream worker.

Reads MJPEG (``multipart/x-mixed-replace``) or JPEG snapshot URLs directly from
the backend, runs the existing inference pipeline and feeds ``SystemService``.
Keeping the reader server-side means sorting continues even when no dashboard
tab is open, and the device API key never reaches the browser.
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime

import httpx
from starlette.concurrency import run_in_threadpool

from app.core.config import Settings
from app.core.errors import AppError
from app.core.time import utcnow
from app.services.detection import DetectionService
from app.services.image import decode_image_bytes
from app.services.system import SystemService

logger = logging.getLogger(__name__)

JPEG_START = b"\xff\xd8"
JPEG_END = b"\xff\xd9"
MAX_BUFFER_BYTES = 8 * 1024 * 1024


def extract_jpeg_frames(buffer: bytes) -> tuple[list[bytes], bytes]:
    """Split a byte buffer into complete JPEG frames.

    Returns ``(frames, remainder)``. Trailing partial data is kept so the next
    network chunk can complete it.
    """

    frames: list[bytes] = []
    data = buffer
    while True:
        start = data.find(JPEG_START)
        if start < 0:
            return frames, b""
        end = data.find(JPEG_END, start + len(JPEG_START))
        if end < 0:
            return frames, data[start:]
        frames.append(data[start : end + len(JPEG_END)])
        data = data[end + len(JPEG_END) :]


class IpCameraStreamError(Exception):
    """Raised when the upstream stream cannot be read."""


def _friendly_error(exc: Exception) -> str:
    if isinstance(exc, IpCameraStreamError):
        return str(exc)
    if isinstance(exc, httpx.HTTPStatusError):
        return f"Kamera IP membalas HTTP {exc.response.status_code}."
    if isinstance(exc, httpx.TimeoutException):
        return "Koneksi kamera IP timeout."
    if isinstance(exc, httpx.RequestError):
        return "Tidak dapat terhubung ke kamera IP."
    return "Stream kamera IP gagal dibaca."


class IpCameraService:
    def __init__(
        self,
        settings: Settings,
        detection_service: DetectionService,
        system_service: SystemService,
        session_factory,
    ) -> None:
        self.settings = settings
        self.detection_service = detection_service
        self.system_service = system_service
        self.session_factory = session_factory
        self._task: asyncio.Task[None] | None = None
        self._latest_frame: bytes | None = None
        self._latest_frame_at: datetime | None = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._supervisor(), name="greenwaste-ip-camera")

    async def stop(self) -> None:
        await self._cancel_task()
        self._latest_frame = None
        self._latest_frame_at = None

    async def reconfigure(self) -> None:
        """Restart the reader after the source or connection settings change."""

        self._latest_frame = None
        self._latest_frame_at = None
        await self._cancel_task()
        await self.start()

    async def _cancel_task(self) -> None:
        task = self._task
        self._task = None
        if task is None:
            return
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):  # noqa: BLE001 - shutdown best effort
            pass

    # ------------------------------------------------------------------ accessors
    def latest_frame(self) -> tuple[bytes | None, datetime | None]:
        return self._latest_frame, self._latest_frame_at

    # ------------------------------------------------------------------ worker
    async def _supervisor(self) -> None:
        while True:
            try:
                source, url, api_key, api_key_header, revision = (
                    await self.system_service.camera_settings()
                )
                if source != "ipcam":
                    await asyncio.sleep(0.5)
                    continue
                if not url:
                    await self.system_service.set_ip_camera_status(
                        "error", "URL kamera IP belum diatur."
                    )
                    await asyncio.sleep(1.0)
                    continue

                await self.system_service.set_ip_camera_status("connecting", None)
                await self._consume(url, api_key, api_key_header, revision)
                raise IpCameraStreamError("Stream kamera IP berakhir.")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - worker must keep retrying
                logger.warning("IP camera stream failed: %s", exc)
                await self.system_service.set_ip_camera_status("error", _friendly_error(exc))
                await asyncio.sleep(self.settings.ip_camera_retry_seconds)

    async def _consume(
        self,
        url: str,
        api_key: str | None,
        api_key_header: str,
        revision: int,
    ) -> None:
        headers = {"Accept": "multipart/x-mixed-replace, image/jpeg, image/*"}
        if api_key:
            headers[api_key_header] = api_key

        timeout = httpx.Timeout(
            connect=min(self.settings.ip_camera_timeout_seconds, 10.0),
            read=None,
            write=self.settings.ip_camera_timeout_seconds,
            pool=self.settings.ip_camera_timeout_seconds,
        )

        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            async with client.stream("GET", url, headers=headers) as response:
                if response.status_code >= 400:
                    raise httpx.HTTPStatusError(
                        f"HTTP {response.status_code}",
                        request=response.request,
                        response=response,
                    )

                content_type = response.headers.get("content-type", "").lower()
                is_multipart = "multipart" in content_type
                buffer = b""
                last_processed = 0.0

                async for chunk in response.aiter_bytes():
                    if await self._revision_changed(revision):
                        return

                    buffer += chunk
                    if len(buffer) > MAX_BUFFER_BYTES:
                        buffer = buffer[-MAX_BUFFER_BYTES:]

                    frames, buffer = extract_jpeg_frames(buffer)
                    for frame in frames:
                        now = time.monotonic()
                        if now - last_processed < self.settings.ip_camera_poll_seconds:
                            continue
                        last_processed = now
                        if not await self._process_frame(frame, revision):
                            return

                    # A plain JPEG endpoint returns one image per request.
                    if frames and not is_multipart:
                        break

                if not is_multipart:
                    await asyncio.sleep(self.settings.ip_camera_poll_seconds)
                    return

                raise IpCameraStreamError("Stream kamera IP berakhir.")

    async def _revision_changed(self, revision: int) -> bool:
        _, _, _, _, current = await self.system_service.camera_settings()
        return current != revision

    async def _process_frame(self, frame: bytes, revision: int) -> bool:
        if len(frame) > self.settings.max_upload_bytes:
            logger.warning("IP camera frame exceeds upload limit; skipping")
            return True

        try:
            image = await run_in_threadpool(
                decode_image_bytes, frame, self.settings.max_image_dimension
            )
        except AppError:
            logger.debug("IP camera delivered a frame that is not a valid image")
            return True

        self._latest_frame = frame
        self._latest_frame_at = utcnow()

        try:
            await self.detection_service.run(
                image,
                session_factory=self.session_factory,
                source="ipcam",
                filename=None,
                return_masks=False,
                save=True,
            )
        except Exception:  # noqa: BLE001 - one bad frame must not kill the stream
            logger.exception("IP camera inference failed")
            return True

        if await self._revision_changed(revision):
            return False

        await self.system_service.set_ip_camera_status(
            "online", None, last_frame_at=self._latest_frame_at
        )
        return True
