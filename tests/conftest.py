"""Shared pytest fixtures."""

from __future__ import annotations

import io

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from PIL import Image, ImageDraw

from app.core.config import REPO_ROOT, Settings
from app.main import create_app


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        environment="test",
        debug=False,
        inference_backend="mock",
        database_url=f"sqlite+aiosqlite:///{tmp_path / 'test.db'}",
        data_dir=tmp_path,
        class_config_path=REPO_ROOT / "config" / "classes.json",
        persist_detections=True,
        admin_api_key="test-admin",
        simulation_enabled=False,
        seed_demo_reviews=False,
    )


@pytest_asyncio.fixture
async def app(settings):
    application = create_app(settings)
    async with application.router.lifespan_context(application):
        yield application


@pytest_asyncio.fixture
async def client(app):
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as http_client:
        yield http_client


def make_png(width: int = 320, height: int = 240) -> bytes:
    image = Image.new("RGB", (width, height), color=(90, 120, 60))
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 40, 180, 190), fill=(210, 180, 40), outline=(30, 30, 30), width=3)
    draw.ellipse((200, 80, 290, 170), fill=(80, 160, 220))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def sample_png() -> bytes:
    return make_png()
