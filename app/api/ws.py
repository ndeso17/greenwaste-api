"""WebSocket endpoint for live-camera frames."""

from __future__ import annotations

import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.errors import AppError
from app.services.image import decode_image_bytes

logger = logging.getLogger(__name__)
router = APIRouter(tags=["live"])


@router.websocket("/ws/detections")
async def detections_websocket(
    websocket: WebSocket,
    return_masks: bool = False,
    save: bool = False,
) -> None:
    """Receive binary image frames, return detection JSON per frame.

    Protocol:
      * client connects -> server sends ``{"type": "ready", ...}``
      * client sends binary JPEG/PNG -> server sends ``{"type": "detection", "data": ...}``
      * client sends text ``ping`` -> server sends ``{"type": "pong"}``
    """

    await websocket.accept()
    settings = websocket.app.state.settings
    service = websocket.app.state.detection_service
    await websocket.send_json(
        {"type": "ready", "model": service.model_info.model_dump(mode="json")}
    )

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            payload = message.get("bytes")
            text = message.get("text")

            if payload:
                if len(payload) > settings.max_upload_bytes:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "error": {
                                "code": "payload_too_large",
                                "message": (f"Frame exceeds the {settings.max_upload_mb} MB limit"),
                            },
                        }
                    )
                    continue

                try:
                    image = decode_image_bytes(payload, settings.max_image_dimension)
                    result = await service.run(
                        image,
                        session_factory=websocket.app.state.session_factory,
                        source="websocket",
                        filename=None,
                        return_masks=return_masks,
                        save=save,
                    )
                    await websocket.send_json(
                        {"type": "detection", "data": result.model_dump(mode="json")}
                    )
                except AppError as exc:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "error": {"code": exc.code, "message": exc.message},
                        }
                    )
                except Exception:
                    logger.exception("WebSocket inference failed")
                    await websocket.send_json(
                        {
                            "type": "error",
                            "error": {
                                "code": "inference_failed",
                                "message": "Inference failed for this frame",
                            },
                        }
                    )
                continue

            if text is not None:
                if text.strip().lower() in {"ping", "health"}:
                    await websocket.send_json({"type": "pong"})
                else:
                    await websocket.send_json(
                        {
                            "type": "error",
                            "error": {
                                "code": "unsupported_message",
                                "message": "Send a binary image frame or the text 'ping'",
                            },
                        }
                    )

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except RuntimeError:
        # Raised when the socket is already closed while sending.
        logger.info("WebSocket closed during send")
