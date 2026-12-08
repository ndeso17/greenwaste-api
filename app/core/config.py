"""Application-wide configuration loaded from environment variables / .env."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal
from zoneinfo import ZoneInfo

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        env_prefix="GREENWASTE_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    # Application
    app_name: str = "GreenWaste API"
    app_version: str = "0.1.0"
    environment: Literal["local", "test", "production"] = "local"
    debug: bool = False
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"
    timezone: str = "Asia/Jakarta"

    # HTTP
    cors_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    max_upload_mb: int = Field(default=10, gt=0)
    max_image_dimension: int = Field(default=8192, ge=8)

    # Persistence
    data_dir: Path = REPO_ROOT / "data"
    database_url: str | None = None
    persist_detections: bool = True

    # Models
    model_dir: Path = REPO_ROOT.parent / "model"
    detector_model_filename: str = "best.onnx"
    classifier_model_filename: str = "resnet18_model.onnx"
    class_config_path: Path = REPO_ROOT / "config" / "classes.json"
    inference_backend: Literal["auto", "onnx", "mock"] = "auto"
    detector_enabled: bool = True
    classifier_enabled: bool = True

    # Detector (YOLOv8 segmentation ONNX)
    detector_input_size: int = Field(default=640, gt=0)
    detector_confidence_threshold: float = Field(default=0.25, ge=0.0, le=1.0)
    detector_iou_threshold: float = Field(default=0.45, ge=0.0, le=1.0)
    detector_max_detections: int = Field(default=50, gt=0)

    # Classifier (ResNet18 ONNX)
    classifier_input_size: int = Field(default=224, gt=0)
    classifier_confidence_threshold: float = Field(default=0.40, ge=0.0, le=1.0)

    # Runtime
    onnx_intra_op_threads: int = Field(default=2, ge=1)
    return_masks_default: bool = False

    # Simple admin protection for review moderation endpoints.
    # Empty means the endpoints are open (local demo mode).
    admin_api_key: str | None = None
    review_max_items: int = Field(default=200, ge=1)

    @field_validator("timezone")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        ZoneInfo(value)
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: Any) -> Any:
        if isinstance(value, str):
            text = value.strip()
            if not text:
                return []
            if text.startswith("["):
                return json.loads(text)
            return [item.strip() for item in text.split(",") if item.strip()]
        return value

    @field_validator("admin_api_key", mode="before")
    @classmethod
    def _empty_string_to_none(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def _resolve_path(self, value: Path) -> Path:
        expanded = value.expanduser()
        if expanded.is_absolute():
            return expanded.resolve()
        return (REPO_ROOT / expanded).resolve()

    @property
    def resolved_data_dir(self) -> Path:
        return self._resolve_path(self.data_dir)

    @property
    def resolved_class_config_path(self) -> Path:
        return self._resolve_path(self.class_config_path)

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        db_path = self.resolved_data_dir / "greenwaste.db"
        return f"sqlite+aiosqlite:///{db_path}"

    @property
    def detector_model_path(self) -> Path:
        return self._resolve_path(self.model_dir) / self.detector_model_filename

    @property
    def classifier_model_path(self) -> Path:
        return self._resolve_path(self.model_dir) / self.classifier_model_filename

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        self.resolved_data_dir.mkdir(parents=True, exist_ok=True)
        url = self.resolved_database_url
        if url.startswith("sqlite") and ":memory:" not in url:
            raw_path = url.split("///", 1)[-1]
            if raw_path:
                Path(raw_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    return Settings()
