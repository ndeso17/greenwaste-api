"""WebSocket live-frame test."""

from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import make_png


def test_websocket_ping_and_frame(settings):
    application = create_app(settings)
    with TestClient(application) as client:
        with client.websocket_connect("/ws/detections?save=false") as websocket:
            ready = websocket.receive_json()
            assert ready["type"] == "ready"
            assert ready["model"]["backend"] == "mock"

            websocket.send_text("ping")
            assert websocket.receive_json() == {"type": "pong"}

            websocket.send_bytes(make_png(160, 120))
            message = websocket.receive_json()
            assert message["type"] == "detection"
            assert message["data"]["detections"]
            assert message["data"]["source"] == "websocket"
