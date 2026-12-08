"""IP camera configuration and JPEG framing tests."""

from __future__ import annotations

import io

from PIL import Image

from app.services.ip_camera import extract_jpeg_frames

ADMIN = {"X-Admin-Key": "test-admin"}


def _jpeg(color: tuple[int, int, int]) -> bytes:
    image = Image.new("RGB", (32, 24), color=color)
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def test_extract_jpeg_frames_handles_partial_buffers():
    first = _jpeg((255, 0, 0))
    second = _jpeg((0, 255, 0))
    payload = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + first + b"\r\n" + second

    frames, remainder = extract_jpeg_frames(payload)
    assert frames == [first, second]
    assert remainder == b""

    split = len(first) // 2
    frames, remainder = extract_jpeg_frames(first[:split])
    assert frames == []
    assert remainder == first[:split]

    frames, remainder = extract_jpeg_frames(remainder + first[split:])
    assert frames == [first]
    assert remainder == b""


async def test_ip_camera_config_is_admin_only_and_token_stays_secret(client):
    denied = await client.post(
        "/api/v1/system/ip-camera",
        json={"url": "http://127.0.0.1:9/video", "api_key": "secret-token"},
    )
    assert denied.status_code == 401

    configured = await client.post(
        "/api/v1/system/ip-camera",
        headers=ADMIN,
        json={"url": "http://127.0.0.1:9/video", "api_key": "secret-token"},
    )
    assert configured.status_code == 200
    body = configured.json()
    assert body["ip_camera"]["url"] == "http://127.0.0.1:9/video"
    assert body["ip_camera"]["api_key_header"] == "X-Api-Key"
    assert body["ip_camera"]["token_set"] is True
    assert "secret-token" not in configured.text

    # Omitting api_key keeps the stored token.
    kept = await client.post(
        "/api/v1/system/ip-camera",
        headers=ADMIN,
        json={"url": "http://127.0.0.1:9/video2"},
    )
    assert kept.status_code == 200
    assert kept.json()["ip_camera"]["url"] == "http://127.0.0.1:9/video2"
    assert kept.json()["ip_camera"]["token_set"] is True

    # An explicit empty string clears it.
    cleared = await client.post(
        "/api/v1/system/ip-camera",
        headers=ADMIN,
        json={"url": "http://127.0.0.1:9/video", "api_key": ""},
    )
    assert cleared.status_code == 200
    assert cleared.json()["ip_camera"]["token_set"] is False

    invalid = await client.post(
        "/api/v1/system/ip-camera",
        headers=ADMIN,
        json={"url": "rtsp://127.0.0.1/live"},
    )
    assert invalid.status_code == 422


async def test_ip_camera_source_requires_url_and_serves_frame_when_ready(client):
    missing = await client.post(
        "/api/v1/system/camera-source", headers=ADMIN, json={"camera_source": "ipcam"}
    )
    assert missing.status_code == 200
    assert missing.json()["camera_source"] == "ipcam"
    assert missing.json()["ip_camera"]["status"] == "error"
    assert missing.json()["ip_camera"]["error"] == "URL kamera IP belum diatur."

    no_frame = await client.get("/api/v1/system/ip-camera/frame")
    assert no_frame.status_code == 404

    configured = await client.post(
        "/api/v1/system/ip-camera",
        headers=ADMIN,
        json={"url": "http://127.0.0.1:9/video", "api_key": "secret-token"},
    )
    assert configured.status_code == 200
    assert configured.json()["ip_camera"]["status"] == "connecting"

    simulation = await client.post(
        "/api/v1/system/camera-source", headers=ADMIN, json={"camera_source": "simulation"}
    )
    assert simulation.status_code == 200
    assert simulation.json()["ip_camera"]["status"] == "idle"
