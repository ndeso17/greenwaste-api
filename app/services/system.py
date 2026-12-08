"""In-memory machine state and sorting business logic.

The dashboard is a thin client: bin levels, actuator motion, telemetry and the
AUTO-mode sorting loop all live here. Real inference (upload or live-camera
WebSocket) feeds ``record_detections`` so hardware and simulation share one
state machine.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from app.core.config import Settings
from app.core.time import utcnow
from app.domain import CATEGORY_METADATA, CATEGORY_ORDER, WasteCategory
from app.schemas.detection import BoundingBox
from app.schemas.system import (
    ActuatorOut,
    BinOut,
    BinStatus,
    CameraSource,
    DetectionEventOut,
    IpCameraInfoOut,
    IpCameraStatus,
    SystemSnapshot,
    TelemetryOut,
)

logger = logging.getLogger(__name__)

CATEGORY_MAX_ITEMS: dict[WasteCategory, int] = {
    WasteCategory.KACA: 100,
    WasteCategory.KARDUS: 100,
    WasteCategory.KERTAS: 150,
    WasteCategory.LOGAM: 100,
    WasteCategory.ORGANIK: 150,
    WasteCategory.PLASTIK: 200,
}

CATEGORY_ICONS: dict[WasteCategory, str] = {
    WasteCategory.KACA: "Wine",
    WasteCategory.KARDUS: "Box",
    WasteCategory.KERTAS: "FileText",
    WasteCategory.LOGAM: "Shield",
    WasteCategory.ORGANIK: "Sprout",
    WasteCategory.PLASTIK: "Recycle",
}

# Demo seed mirrors the old frontend mock so the first render already looks alive.
DEMO_COUNTS: dict[WasteCategory, int] = {
    WasteCategory.KACA: 42,
    WasteCategory.KARDUS: 58,
    WasteCategory.KERTAS: 123,
    WasteCategory.LOGAM: 35,
    WasteCategory.ORGANIK: 72,
    WasteCategory.PLASTIK: 184,
}

SAMPLE_ITEMS: dict[WasteCategory, tuple[str, ...]] = {
    WasteCategory.KACA: (
        "Botol Sirup Kaca",
        "Gelas Kaca Bening",
        "Toples Selai Kaca",
        "Botol Parfum Kaca",
    ),
    WasteCategory.KARDUS: (
        "Kardus Paket Belanja",
        "Kotak Makanan Kardus",
        "Karton Kemasan",
        "Lembaran Kardus",
    ),
    WasteCategory.KERTAS: (
        "Kertas HVS Bekas",
        "Majalah Lama",
        "Koran Bekas",
        "Amplop Cokelat",
    ),
    WasteCategory.LOGAM: (
        "Kaleng Minuman",
        "Kaleng Biskuit",
        "Tutup Botol Logam",
        "Kaleng Sarden",
    ),
    WasteCategory.ORGANIK: (
        "Kulit Pisang",
        "Sisa Buah",
        "Daun & Ranting",
        "Sisa Sayuran",
    ),
    WasteCategory.PLASTIK: (
        "Botol Air Mineral",
        "Gelas Plastik Minuman",
        "Kantong Plastik",
        "Wadah Makanan Plastik",
    ),
}

AUTO_WEIGHTS: tuple[float, ...] = (0.12, 0.15, 0.20, 0.10, 0.18, 0.25)


@dataclass(frozen=True, slots=True)
class RecordedDetection:
    """A detected/sorted object passed in by inference or the simulator."""

    id: str
    category: WasteCategory
    english_name: str
    confidence: float
    bbox: tuple[float, float, float, float]
    item_name: str
    created_at: datetime


def _bin_status(capacity_percent: int) -> BinStatus:
    if capacity_percent >= 90:
        return "Penuh!"
    if capacity_percent >= 75:
        return "Hampir Penuh"
    return "Masih Muat"


class SystemService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = asyncio.Lock()
        self._rng = random.Random()
        self._started_monotonic = time.monotonic()
        self._today = self._local_today()

        seed_counts = DEMO_COUNTS if settings.system_seed_demo_state else {}
        self._counts: dict[WasteCategory, int] = {
            category: int(seed_counts.get(category, 0)) for category in CATEGORY_ORDER
        }
        self._mode: str = "AUTO"
        self._emergency_stopped = False
        self._paused = False
        self._conveyor_speed = 25
        self._camera_source: CameraSource = "simulation"
        self._ip_camera_url: str | None = settings.ip_camera_url
        self._ip_camera_api_key: str | None = settings.ip_camera_api_key
        self._ip_camera_api_key_header = settings.ip_camera_api_key_header
        self._ip_camera_status: IpCameraStatus = "idle"
        self._ip_camera_error: str | None = None
        self._ip_camera_last_frame_at: datetime | None = None
        self._camera_revision = 0
        self._arm_angles: dict[WasteCategory, int] = {
            category: CATEGORY_METADATA[category].servo_target_angle
            for category in CATEGORY_ORDER
        }
        self._cycle_count = sum(self._counts.values())
        self._total_sorted_today = sum(self._counts.values())
        self._actuator_state = "Standby"
        self._active_target: WasteCategory | None = None
        self._servo_angle = 0
        self._last_action_at: datetime | None = None
        self._latency_ms = 14
        self._fps = 29
        self._throughput_window: list[float] = []
        self._current_detection: RecordedDetection | None = None

        self._loop_task: asyncio.Task[None] | None = None
        self._reset_task: asyncio.Task[None] | None = None

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        if self.settings.simulation_enabled and self._loop_task is None:
            self._loop_task = asyncio.create_task(
                self._simulation_loop(), name="greenwaste-simulation"
            )

    async def stop(self) -> None:
        tasks = [task for task in (self._loop_task, self._reset_task) if task is not None]
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001 - shutdown best effort
                pass
        self._loop_task = None
        self._reset_task = None

    # ------------------------------------------------------------------ helpers
    def _local_today(self):
        return datetime.now(ZoneInfo(self.settings.timezone)).date()

    def _refresh_day(self) -> None:
        today = self._local_today()
        if today != self._today:
            self._today = today
            self._total_sorted_today = sum(self._counts.values())
            self._throughput_window.clear()

    def _capacity(self, category: WasteCategory) -> int:
        maximum = CATEGORY_MAX_ITEMS[category]
        return min(100, round(self._counts[category] / maximum * 100))

    def _dominant(self) -> tuple[WasteCategory, int]:
        category = max(CATEGORY_ORDER, key=lambda item: self._counts[item])
        total = sum(self._counts.values())
        percentage = round(self._counts[category] / total * 100) if total else 0
        return category, percentage

    def _throughput(self) -> int:
        cutoff = time.monotonic() - 3600
        self._throughput_window = [stamp for stamp in self._throughput_window if stamp >= cutoff]
        return len(self._throughput_window)

    # ------------------------------------------------------------------ snapshot
    async def snapshot(self) -> SystemSnapshot:
        async with self._lock:
            return self._snapshot_locked()

    def _snapshot_locked(self) -> SystemSnapshot:
        self._refresh_day()
        dominant_category, dominant_percentage = self._dominant()
        uptime_seconds = int(time.monotonic() - self._started_monotonic)
        actuator_speed = 0 if self._emergency_stopped else self._conveyor_speed

        bins = [
            BinOut(
                category=category,
                english_name=CATEGORY_METADATA[category].english_name,
                icon_name=CATEGORY_ICONS[category],
                color=CATEGORY_METADATA[category].color,
                servo_target_angle=self._arm_angles[category],
                capacity_percent=self._capacity(category),
                item_count=self._counts[category],
                max_items=CATEGORY_MAX_ITEMS[category],
                status=_bin_status(self._capacity(category)),
            )
            for category in CATEGORY_ORDER
        ]

        actuator = ActuatorOut(
            state=self._actuator_state,
            active_target_bin=self._active_target,
            servo_angle=self._servo_angle,
            conveyor_speed=actuator_speed,
            last_action_at=self._last_action_at,
            cycle_count=self._cycle_count,
        )

        telemetry = TelemetryOut(
            is_online=True,
            latency_ms=self._latency_ms,
            fps=self._fps,
            mode=self._mode,
            is_emergency_stopped=self._emergency_stopped,
            total_sorted_today=self._total_sorted_today,
            throughput_per_hour=self._throughput(),
            dominant_category=dominant_category,
            dominant_percentage=dominant_percentage,
            uptime_seconds=uptime_seconds,
        )

        current = self._current_detection
        current_out = (
            DetectionEventOut(
                id=current.id,
                category=current.category,
                english_name=current.english_name,
                confidence=round(current.confidence, 2),
                created_at=current.created_at,
                bbox=BoundingBox(
                    x=current.bbox[0],
                    y=current.bbox[1],
                    width=current.bbox[2],
                    height=current.bbox[3],
                ),
                item_name=current.item_name,
            )
            if current is not None
            else None
        )

        return SystemSnapshot(
            mode=self._mode,
            is_emergency_stopped=self._emergency_stopped,
            is_paused=self._paused,
            conveyor_speed=self._conveyor_speed,
            camera_source=self._camera_source,
            ip_camera=IpCameraInfoOut(
                url=self._ip_camera_url,
                api_key_header=self._ip_camera_api_key_header,
                token_set=bool(self._ip_camera_api_key),
                status=self._ip_camera_status,
                error=self._ip_camera_error,
                last_frame_at=self._ip_camera_last_frame_at,
            ),
            telemetry=telemetry,
            bins=bins,
            actuator=actuator,
            current_detection=current_out,
        )

    # ------------------------------------------------------------------ control
    async def set_mode(self, mode: str) -> SystemSnapshot:
        async with self._lock:
            if mode not in {"AUTO", "MANUAL"}:
                raise ValueError(f"Unknown mode {mode!r}")
            self._mode = mode
            self._set_idle_locked()
            return self._snapshot_locked()

    async def toggle_mode(self) -> SystemSnapshot:
        async with self._lock:
            self._mode = "MANUAL" if self._mode == "AUTO" else "AUTO"
            self._set_idle_locked()
            return self._snapshot_locked()

    def _set_idle_locked(self) -> None:
        self._active_target = None
        self._servo_angle = 0
        self._actuator_state = "Idle" if self._mode == "MANUAL" else "Standby"
        self._cancel_reset_locked()

    async def emergency_stop(self) -> SystemSnapshot:
        async with self._lock:
            self._emergency_stopped = True
            self._actuator_state = "Emergency Stopped"
            self._active_target = None
            self._servo_angle = 0
            self._cancel_reset_locked()
            return self._snapshot_locked()

    async def reset_emergency(self) -> SystemSnapshot:
        async with self._lock:
            self._emergency_stopped = False
            self._actuator_state = "Idle" if self._mode == "MANUAL" else "Standby"
            self._active_target = None
            self._servo_angle = 0
            return self._snapshot_locked()

    async def set_paused(self, paused: bool) -> SystemSnapshot:
        async with self._lock:
            self._paused = paused
            return self._snapshot_locked()

    async def toggle_pause(self) -> SystemSnapshot:
        async with self._lock:
            self._paused = not self._paused
            return self._snapshot_locked()

    async def set_conveyor_speed(self, speed: int) -> SystemSnapshot:
        async with self._lock:
            self._conveyor_speed = max(0, min(50, int(speed)))
            return self._snapshot_locked()

    async def set_camera_source(self, source: CameraSource) -> SystemSnapshot:
        async with self._lock:
            if source not in {"simulation", "webcam", "ipcam"}:
                raise ValueError(f"Unknown camera source {source!r}")
            self._camera_source = source
            self._camera_revision += 1
            if source == "ipcam":
                self._ip_camera_status = "connecting" if self._ip_camera_url else "error"
                self._ip_camera_error = (
                    None if self._ip_camera_url else "URL kamera IP belum diatur."
                )
            else:
                self._ip_camera_status = "idle"
                self._ip_camera_error = None
                self._ip_camera_last_frame_at = None
            return self._snapshot_locked()

    async def configure_ip_camera(
        self,
        url: str,
        api_key: str | None,
        *,
        update_api_key: bool,
    ) -> SystemSnapshot:
        async with self._lock:
            self._ip_camera_url = url
            if update_api_key:
                self._ip_camera_api_key = api_key
            self._camera_revision += 1
            if self._camera_source == "ipcam":
                self._ip_camera_status = "connecting"
                self._ip_camera_error = None
                self._ip_camera_last_frame_at = None
            return self._snapshot_locked()

    async def camera_settings(
        self,
    ) -> tuple[CameraSource, str | None, str | None, str, int]:
        """Snapshot of the IP camera config used by the stream worker."""
        async with self._lock:
            return (
                self._camera_source,
                self._ip_camera_url,
                self._ip_camera_api_key,
                self._ip_camera_api_key_header,
                self._camera_revision,
            )

    async def set_ip_camera_status(
        self,
        status: IpCameraStatus,
        error: str | None = None,
        *,
        last_frame_at: datetime | None = None,
    ) -> None:
        async with self._lock:
            if self._camera_source != "ipcam":
                return
            self._ip_camera_status = status
            self._ip_camera_error = error
            if last_frame_at is not None:
                self._ip_camera_last_frame_at = last_frame_at

    async def set_arm_angle(self, category: WasteCategory, angle: int) -> SystemSnapshot:
        async with self._lock:
            self._arm_angles[category] = max(-75, min(75, int(angle)))
            return self._snapshot_locked()

    async def reset_arm_angle(self, category: WasteCategory) -> SystemSnapshot:
        async with self._lock:
            self._arm_angles[category] = CATEGORY_METADATA[category].servo_target_angle
            return self._snapshot_locked()

    async def empty_bin(self, category: WasteCategory) -> SystemSnapshot:
        async with self._lock:
            self._counts[category] = 0
            self._refresh_day()
            return self._snapshot_locked()

    async def manual_trigger(self, category: WasteCategory) -> SystemSnapshot:
        if self._emergency_stopped:
            return await self.snapshot()
        meta = CATEGORY_METADATA[category]
        samples = SAMPLE_ITEMS[category]
        event = RecordedDetection(
            id=f"MAN-{self._rng.randint(1000, 9999)}",
            category=category,
            english_name=meta.english_name,
            confidence=99.0,
            bbox=(38.0, 35.0, 24.0, 30.0),
            item_name=f"[Manual] {self._rng.choice(samples)}",
            created_at=utcnow(),
        )
        await self.record_detections([event])
        return await self.snapshot()

    # ------------------------------------------------------------------ sorting
    async def record_detections(self, detections: list[RecordedDetection]) -> None:
        if not detections:
            return
        async with self._lock:
            self._refresh_day()
            for event in detections:
                self._counts[event.category] += 1
                self._total_sorted_today += 1
                self._cycle_count += 1
                self._throughput_window.append(time.monotonic())

            best = max(detections, key=lambda item: item.confidence)
            self._current_detection = best
            self._last_action_at = utcnow()
            self._actuator_state = f"Diverting to Bin: {best.category.value}"
            self._active_target = best.category
            self._servo_angle = self._arm_angles[best.category]
            self._schedule_reset_locked()

    def _schedule_reset_locked(self) -> None:
        self._cancel_reset_locked()
        target = self._active_target
        self._reset_task = asyncio.create_task(
            self._reset_actuator_after(target), name="greenwaste-actuator-reset"
        )

    def _cancel_reset_locked(self) -> None:
        if self._reset_task is not None and not self._reset_task.done():
            self._reset_task.cancel()
        self._reset_task = None

    async def _reset_actuator_after(self, target: WasteCategory | None) -> None:
        try:
            await asyncio.sleep(1.2)
            async with self._lock:
                if self._emergency_stopped:
                    return
                if target is not None and self._active_target != target:
                    return
                self._active_target = None
                self._servo_angle = 0
                self._actuator_state = "Idle" if self._mode == "MANUAL" else "Standby"
        except asyncio.CancelledError:
            raise

    # ------------------------------------------------------------------ simulation
    async def _simulation_loop(self) -> None:
        last_event = time.monotonic()
        while True:
            try:
                await asyncio.sleep(0.5)
                now = time.monotonic()

                async with self._lock:
                    self._latency_ms = self._rng.randint(10, 18)
                    self._fps = self._rng.randint(27, 31)
                    running = (
                        self._mode == "AUTO"
                        and not self._emergency_stopped
                        and not self._paused
                        and self._camera_source == "simulation"
                        and self._conveyor_speed > 0
                    )
                    speed = self._conveyor_speed

                if not running:
                    last_event = now
                    continue

                interval = max(1.2, 75.0 / speed)
                if now - last_event < interval:
                    continue
                last_event = now
                await self._simulate_one()
            except asyncio.CancelledError:
                raise
            except Exception:  # pragma: no cover - defensive loop guard
                logger.exception("Simulation loop iteration failed")

    async def _simulate_one(self) -> None:
        category = self._weighted_category()
        meta = CATEGORY_METADATA[category]
        event = RecordedDetection(
            id=f"SIM-{self._rng.randint(1000, 9999)}",
            category=category,
            english_name=meta.english_name,
            confidence=float(self._rng.randint(90, 99)),
            bbox=(
                round(self._rng.uniform(35.0, 41.0), 1),
                round(self._rng.uniform(34.0, 39.0), 1),
                float(self._rng.randint(20, 28)),
                float(self._rng.randint(25, 35)),
            ),
            item_name=self._rng.choice(SAMPLE_ITEMS[category]),
            created_at=utcnow(),
        )
        await self.record_detections([event])

    def _weighted_category(self) -> WasteCategory:
        value = self._rng.random()
        accumulated = 0.0
        for index, weight in enumerate(AUTO_WEIGHTS):
            accumulated += weight
            if value <= accumulated:
                return CATEGORY_ORDER[index]
        return CATEGORY_ORDER[-1]
