"""Detection, history, stats and review endpoint tests."""

from __future__ import annotations

import base64


async def test_detection_upload_persists_and_is_queryable(client, sample_png):
    response = await client.post(
        "/api/v1/detections",
        files={"file": ("waste.png", sample_png, "image/png")},
    )
    assert response.status_code == 201, response.text
    body = response.json()

    assert body["id"]
    assert body["image"] == {"filename": "waste.png", "width": 320, "height": 240}
    assert body["model"]["backend"] == "mock"
    assert body["detections"], "mock engine should return at least one detection"

    detection = body["detections"][0]
    assert detection["category"] in {
        "Kaca",
        "Kardus",
        "Kertas",
        "Logam",
        "Organik",
        "Plastik",
    }
    assert 0 <= detection["confidence"] <= 100
    assert 0 <= detection["bbox"]["x"] <= 100
    assert 0 <= detection["bbox"]["y"] <= 100
    assert 0 <= detection["bbox"]["width"] <= 100
    assert 0 <= detection["bbox"]["height"] <= 100
    assert detection["detector"]["confidence"] > 0
    assert detection["classifier"]["confidence"] > 0

    run_id = body["id"]
    detail = await client.get(f"/api/v1/detections/{run_id}")
    assert detail.status_code == 200
    assert detail.json()["id"] == run_id

    history = await client.get("/api/v1/detections", params={"limit": 10})
    assert history.status_code == 200
    assert history.json()["total"] >= 1
    assert any(item["id"] == run_id for item in history.json()["items"])


async def test_detection_base64(client, sample_png):
    payload = {"image_base64": base64.b64encode(sample_png).decode("ascii")}
    response = await client.post("/api/v1/detections/base64", json=payload)
    assert response.status_code == 201, response.text
    assert response.json()["detections"]


async def test_detection_rejects_non_image(client):
    response = await client.post(
        "/api/v1/detections",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415

    response = await client.post(
        "/api/v1/detections",
        files={"file": ("fake.png", b"not really a png", "image/png")},
    )
    assert response.status_code == 400


async def test_detection_save_false_does_not_persist(client, sample_png):
    before = (await client.get("/api/v1/detections")).json()["total"]
    response = await client.post(
        "/api/v1/detections",
        params={"save": "false"},
        files={"file": ("waste.png", sample_png, "image/png")},
    )
    assert response.status_code == 201
    after = (await client.get("/api/v1/detections")).json()["total"]
    assert after == before


async def test_detection_delete(client, sample_png):
    response = await client.post(
        "/api/v1/detections",
        files={"file": ("waste.png", sample_png, "image/png")},
    )
    run_id = response.json()["id"]

    deleted = await client.delete(f"/api/v1/detections/{run_id}")
    assert deleted.status_code == 204

    missing = await client.get(f"/api/v1/detections/{run_id}")
    assert missing.status_code == 404


async def test_stats_summary_and_timeseries(client, sample_png):
    await client.post(
        "/api/v1/detections",
        files={"file": ("waste.png", sample_png, "image/png")},
    )

    summary = await client.get("/api/v1/stats/summary", params={"period": "today"})
    assert summary.status_code == 200
    body = summary.json()
    assert body["total_objects"] >= 1
    assert len(body["categories"]) == 6
    assert body["dominant_category"] is not None
    assert 0 <= body["average_confidence"] <= 100

    series = await client.get(
        "/api/v1/stats/timeseries", params={"period": "24h", "bucket": "hour"}
    )
    assert series.status_code == 200
    assert series.json()["bucket"] == "hour"


async def test_reviews_crud_and_admin_key(client):
    created = await client.post(
        "/api/v1/reviews",
        json={"name": "Bu Siti", "rating": 5, "message": "Sangat membantu!"},
    )
    assert created.status_code == 201, created.text
    review = created.json()
    assert review["name"] == "Bu Siti"
    assert review["admin_reply_message"] is None

    review_id = review["id"]
    denied = await client.post(
        f"/api/v1/reviews/{review_id}/reply",
        json={"message": "Terima kasih!"},
    )
    assert denied.status_code == 401

    accepted = await client.post(
        f"/api/v1/reviews/{review_id}/reply",
        headers={"X-Admin-Key": "test-admin"},
        json={"message": "Terima kasih!"},
    )
    assert accepted.status_code == 200
    assert accepted.json()["admin_reply_message"] == "Terima kasih!"

    listed = await client.get("/api/v1/reviews")
    assert listed.status_code == 200
    assert listed.json()["total"] >= 1

    denied_delete = await client.delete(f"/api/v1/reviews/{review_id}")
    assert denied_delete.status_code == 401

    deleted = await client.delete(
        f"/api/v1/reviews/{review_id}", headers={"X-Admin-Key": "test-admin"}
    )
    assert deleted.status_code == 204


async def test_review_validation(client):
    response = await client.post(
        "/api/v1/reviews",
        json={"name": "   ", "rating": 9, "message": ""},
    )
    assert response.status_code == 422
