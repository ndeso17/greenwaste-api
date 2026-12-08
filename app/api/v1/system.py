"""Machine state, simulation and control endpoints used by the dashboard."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.api.deps import require_admin
from app.domain import WasteCategory
from app.schemas.system import (
    ArmAngleUpdate,
    CameraSourceUpdate,
    ConveyorSpeedUpdate,
    IpCameraConfigUpdate,
    ManualTriggerRequest,
    ModeUpdate,
    PauseUpdate,
    SystemSnapshot,
)
from app.services.system import SystemService

router = APIRouter(prefix="/system", tags=["system"])


def get_system_service(request: Request) -> SystemService:
    return request.app.state.system_service


@router.get("", response_model=SystemSnapshot, summary="Current machine state")
@router.get("/state", response_model=SystemSnapshot, summary="Current machine state")
async def get_state(service: SystemService = Depends(get_system_service)) -> SystemSnapshot:
    return await service.snapshot()


@router.post(
    "/mode",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Set AUTO or MANUAL mode",
)
async def set_mode(
    payload: ModeUpdate,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    return await service.set_mode(payload.mode)


@router.post(
    "/mode/toggle",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Toggle AUTO/MANUAL mode",
)
async def toggle_mode(service: SystemService = Depends(get_system_service)) -> SystemSnapshot:
    return await service.toggle_mode()


@router.post(
    "/emergency-stop",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Stop the machine immediately",
)
async def emergency_stop(service: SystemService = Depends(get_system_service)) -> SystemSnapshot:
    return await service.emergency_stop()


@router.post(
    "/emergency-reset",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Clear the emergency stop",
)
async def emergency_reset(service: SystemService = Depends(get_system_service)) -> SystemSnapshot:
    return await service.reset_emergency()


@router.post(
    "/pause",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Pause or resume the sorting simulation",
)
async def set_pause(
    payload: PauseUpdate,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    return await service.set_paused(payload.paused)


@router.post(
    "/pause/toggle",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Toggle simulation pause",
)
async def toggle_pause(service: SystemService = Depends(get_system_service)) -> SystemSnapshot:
    return await service.toggle_pause()


@router.post(
    "/conveyor-speed",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Set conveyor speed in cm/s",
)
async def set_conveyor_speed(
    payload: ConveyorSpeedUpdate,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    return await service.set_conveyor_speed(payload.speed)


@router.post(
    "/camera-source",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Set the active camera source (simulation or webcam)",
)
async def set_camera_source(
    payload: CameraSourceUpdate,
    request: Request,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    snapshot = await service.set_camera_source(payload.camera_source)
    await request.app.state.ip_camera_service.reconfigure()
    return snapshot


@router.post(
    "/ip-camera",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Configure the IP camera URL and API key",
)
async def configure_ip_camera(
    payload: IpCameraConfigUpdate,
    request: Request,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    snapshot = await service.configure_ip_camera(
        payload.url,
        payload.api_key,
        update_api_key="api_key" in payload.model_fields_set,
    )
    await request.app.state.ip_camera_service.reconfigure()
    return snapshot


@router.get(
    "/ip-camera/frame",
    summary="Latest JPEG frame from the IP camera",
    response_class=Response,
)
async def get_ip_camera_frame(request: Request) -> Response:
    frame, _ = request.app.state.ip_camera_service.latest_frame()
    if frame is None:
        raise HTTPException(status_code=404, detail="Belum ada frame kamera IP")
    return Response(
        content=frame,
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@router.post(
    "/arm-angle/{category}",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Set the armbot placement angle for one category",
)
async def set_arm_angle(
    category: WasteCategory,
    payload: ArmAngleUpdate,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    return await service.set_arm_angle(category, payload.angle)


@router.post(
    "/arm-angle/{category}/reset",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Restore the default armbot angle for one category",
)
async def reset_arm_angle(
    category: WasteCategory,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    return await service.reset_arm_angle(category)


@router.post(
    "/bins/{category}/empty",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Reset one bin to empty",
)
async def empty_bin(
    category: WasteCategory,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    return await service.empty_bin(category)


@router.post(
    "/manual",
    response_model=SystemSnapshot,
    dependencies=[Depends(require_admin)],
    summary="Send one item to a bin manually",
)
async def manual_trigger(
    payload: ManualTriggerRequest,
    service: SystemService = Depends(get_system_service),
) -> SystemSnapshot:
    return await service.manual_trigger(payload.category)
