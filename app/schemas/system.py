"""Schemas for the machine state and control API."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, field_validator

from app.domain import WasteCategory
from app.schemas.common import UTCDateTime
from app.schemas.detection import BoundingBox

BinStatus = Literal["Masih Muat", "Hampir Penuh", "Penuh!"]
SystemMode = Literal["AUTO", "MANUAL"]
CameraSource = Literal["simulation", "webcam", "ipcam"]
IpCameraStatus = Literal["idle", "connecting", "online", "error"]


class BinOut(BaseModel):
    category: WasteCategory
    english_name: str
    icon_name: str
    color: str
    servo_target_angle: int
    capacity_percent: int = Field(ge=0, le=100)
    item_count: int = Field(ge=0)
    max_items: int = Field(gt=0)
    status: BinStatus


class DetectionEventOut(BaseModel):
    id: str
    category: WasteCategory
    english_name: str
    confidence: float = Field(ge=0, le=100)
    created_at: UTCDateTime
    bbox: BoundingBox
    item_name: str


class ActuatorOut(BaseModel):
    state: str
    active_target_bin: WasteCategory | None = None
    servo_angle: int
    conveyor_speed: int
    last_action_at: UTCDateTime | None = None
    cycle_count: int = Field(ge=0)


class TelemetryOut(BaseModel):
    is_online: bool
    latency_ms: int = Field(ge=0)
    fps: int = Field(ge=0)
    mode: SystemMode
    is_emergency_stopped: bool
    total_sorted_today: int = Field(ge=0)
    throughput_per_hour: int = Field(ge=0)
    dominant_category: WasteCategory
    dominant_percentage: int = Field(ge=0, le=100)
    uptime_seconds: int = Field(ge=0)


class IpCameraInfoOut(BaseModel):
    url: str | None = None
    api_key_header: str = "X-Api-Key"
    token_set: bool = False
    status: IpCameraStatus = "idle"
    error: str | None = None
    last_frame_at: UTCDateTime | None = None


class SystemSnapshot(BaseModel):
    mode: SystemMode
    is_emergency_stopped: bool
    is_paused: bool
    conveyor_speed: int = Field(ge=0, le=50)
    camera_source: CameraSource
    ip_camera: IpCameraInfoOut
    telemetry: TelemetryOut
    bins: list[BinOut]
    actuator: ActuatorOut
    current_detection: DetectionEventOut | None = None


class ModeUpdate(BaseModel):
    mode: SystemMode


class PauseUpdate(BaseModel):
    paused: bool


class ConveyorSpeedUpdate(BaseModel):
    speed: int = Field(ge=0, le=50)


class CameraSourceUpdate(BaseModel):
    camera_source: CameraSource


class IpCameraConfigUpdate(BaseModel):
    url: str = Field(min_length=8, max_length=2048)
    # None keeps the stored token, an empty string clears it.
    api_key: str | None = Field(default=None, max_length=512)

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        url = value.strip()
        parts = urlsplit(url)
        if parts.scheme not in {"http", "https"} or not parts.netloc:
            raise ValueError("url must be an absolute http(s) URL")
        return url

    @field_validator("api_key")
    @classmethod
    def _strip_api_key(cls, value: str | None) -> str | None:
        if value is None:
            return None
        key = value.strip()
        return key or None


class ArmAngleUpdate(BaseModel):
    angle: int = Field(ge=-75, le=75)


class ManualTriggerRequest(BaseModel):
    category: WasteCategory


class AdminPinRequest(BaseModel):
    pin: str = Field(min_length=1, max_length=64)


class AdminPinResponse(BaseModel):
    valid: bool
