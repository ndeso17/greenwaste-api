"""Health, readiness and metadata tests."""

from __future__ import annotations


async def test_live(client):
    response = await client.get("/health/live")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
    assert response.headers["X-Request-ID"]


async def test_ready(client):
    response = await client.get("/health/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["backend"] == "mock"
    assert body["detector_loaded"] is True


async def test_meta_lists_model_contract(client):
    response = await client.get("/api/v1/meta")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "GreenWaste API"
    assert len(body["classes"]) == 7
    assert len(body["categories"]) == 6
    assert {item["name"] for item in body["classes"]} == {
        "green",
        "kaca",
        "kardus",
        "kertas",
        "logam",
        "organik",
        "plastik",
    }
    assert body["model"]["backend"] == "mock"


async def test_root(client):
    response = await client.get("/")
    assert response.status_code == 200
    assert response.json()["docs"] == "/docs"
