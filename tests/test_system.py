"""Machine state, control, PIN and inference-to-state tests."""

from __future__ import annotations

ADMIN = {"X-Admin-Key": "test-admin"}


async def test_system_snapshot_is_seeded(client):
    response = await client.get("/api/v1/system")
    assert response.status_code == 200
    body = response.json()

    assert body["mode"] == "AUTO"
    assert body["is_emergency_stopped"] is False
    assert body["conveyor_speed"] == 25
    assert len(body["bins"]) == 6
    assert sum(bin_item["item_count"] for bin_item in body["bins"]) > 0
    assert body["telemetry"]["total_sorted_today"] > 0
    assert body["telemetry"]["dominant_category"] in {
        "Kaca",
        "Kardus",
        "Kertas",
        "Logam",
        "Organik",
        "Plastik",
    }
    assert body["actuator"]["state"] in {"Standby", "Idle"}


async def test_system_controls_require_admin_key(client):
    denied = await client.post("/api/v1/system/emergency-stop")
    assert denied.status_code == 401

    accepted = await client.post("/api/v1/system/mode", headers=ADMIN, json={"mode": "MANUAL"})
    assert accepted.status_code == 200
    assert accepted.json()["mode"] == "MANUAL"
    assert accepted.json()["actuator"]["state"] == "Idle"


async def test_manual_trigger_and_empty_bin(client):
    before = (await client.get("/api/v1/system")).json()
    plastic_before = next(bin for bin in before["bins"] if bin["category"] == "Plastik")

    triggered = await client.post(
        "/api/v1/system/manual", headers=ADMIN, json={"category": "Plastik"}
    )
    assert triggered.status_code == 200
    triggered_body = triggered.json()
    plastic_after = next(bin for bin in triggered_body["bins"] if bin["category"] == "Plastik")
    assert plastic_after["item_count"] == plastic_before["item_count"] + 1
    assert triggered_body["actuator"]["active_target_bin"] == "Plastik"
    assert triggered_body["current_detection"]["category"] == "Plastik"

    emptied = await client.post("/api/v1/system/bins/Plastik/empty", headers=ADMIN)
    assert emptied.status_code == 200
    plastic_empty = next(bin for bin in emptied.json()["bins"] if bin["category"] == "Plastik")
    assert plastic_empty["item_count"] == 0
    assert plastic_empty["capacity_percent"] == 0


async def test_emergency_stop_and_reset(client):
    stopped = await client.post("/api/v1/system/emergency-stop", headers=ADMIN)
    assert stopped.status_code == 200
    assert stopped.json()["is_emergency_stopped"] is True
    assert stopped.json()["actuator"]["state"] == "Emergency Stopped"
    assert stopped.json()["actuator"]["conveyor_speed"] == 0

    reset = await client.post("/api/v1/system/emergency-reset", headers=ADMIN)
    assert reset.status_code == 200
    assert reset.json()["is_emergency_stopped"] is False
    assert reset.json()["actuator"]["conveyor_speed"] == 25

    speed = await client.post(
        "/api/v1/system/conveyor-speed", headers=ADMIN, json={"speed": 40}
    )
    assert speed.status_code == 200
    assert speed.json()["conveyor_speed"] == 40

    paused = await client.post("/api/v1/system/pause/toggle", headers=ADMIN)
    assert paused.status_code == 200
    assert paused.json()["is_paused"] is True


async def test_camera_source_and_armbot_settings(client):
    body = (await client.get("/api/v1/system")).json()
    assert body["camera_source"] == "simulation"
    defaults = {bin_item["category"]: bin_item["servo_target_angle"] for bin_item in body["bins"]}
    assert defaults == {
        "Kaca": -60,
        "Kardus": -35,
        "Kertas": -10,
        "Logam": 15,
        "Organik": 40,
        "Plastik": 65,
    }

    camera = await client.post(
        "/api/v1/system/camera-source", headers=ADMIN, json={"camera_source": "webcam"}
    )
    assert camera.status_code == 200
    assert camera.json()["camera_source"] == "webcam"

    arm = await client.post(
        "/api/v1/system/arm-angle/Kaca", headers=ADMIN, json={"angle": -70}
    )
    assert arm.status_code == 200
    glass = next(bin_item for bin_item in arm.json()["bins"] if bin_item["category"] == "Kaca")
    assert glass["servo_target_angle"] == -70

    triggered = await client.post(
        "/api/v1/system/manual", headers=ADMIN, json={"category": "Kaca"}
    )
    assert triggered.status_code == 200
    assert triggered.json()["actuator"]["servo_angle"] == -70

    restored = await client.post("/api/v1/system/arm-angle/Kaca/reset", headers=ADMIN)
    assert restored.status_code == 200
    glass_reset = next(
        bin_item for bin_item in restored.json()["bins"] if bin_item["category"] == "Kaca"
    )
    assert glass_reset["servo_target_angle"] == -60

    out_of_range = await client.post(
        "/api/v1/system/arm-angle/Kaca", headers=ADMIN, json={"angle": 120}
    )
    assert out_of_range.status_code == 422

    unknown_source = await client.post(
        "/api/v1/system/camera-source", headers=ADMIN, json={"camera_source": "rtsp"}
    )
    assert unknown_source.status_code == 422

    denied = await client.post("/api/v1/system/camera-source", json={"camera_source": "webcam"})
    assert denied.status_code == 401


async def test_admin_pin_is_verified_by_backend(client):
    valid = await client.post("/api/v1/auth/admin-pin", json={"pin": "123456"})
    assert valid.status_code == 200
    assert valid.json() == {"valid": True}

    invalid = await client.post("/api/v1/auth/admin-pin", json={"pin": "999999"})
    assert invalid.status_code == 200
    assert invalid.json() == {"valid": False}


async def test_detection_upload_updates_machine_state(client, sample_png):
    before = (await client.get("/api/v1/system")).json()["telemetry"]["total_sorted_today"]

    response = await client.post(
        "/api/v1/detections",
        files={"file": ("waste.png", sample_png, "image/png")},
    )
    assert response.status_code == 201
    detected = len(response.json()["detections"])

    after_body = (await client.get("/api/v1/system")).json()
    assert after_body["telemetry"]["total_sorted_today"] == before + detected
    assert after_body["current_detection"] is not None
