"""HTTP routes."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.responses import HTMLResponse
from sse_starlette.sse import EventSourceResponse

from mofmind.agents.schemas import Trajectory, TrajectoryRequest
from mofmind.agents.tools import inspect_mofbrain_latent_trajectory
from mofmind.api.schemas import HealthResponse, SyncResponse
from mofmind.api.streaming import diary_events
from mofmind.api.web import PAGE
from mofmind.core.decorators import privacy_schema_guard
from mofmind.core.privacy import PrivacyViolation, inspect_payload
from mofmind.domain.events import SyncRequest

router = APIRouter()
Moflin = Annotated[str, PathParam(pattern=r"^MF-[A-Z0-9]{5}$")]


def services(request: Request) -> Any:
    return request.app.state.services


Services = Annotated[Any, Depends(services)]


@router.get("/", response_class=HTMLResponse)
async def page() -> str:
    return PAGE


@router.get("/v1/health")
@privacy_schema_guard
async def health(svc: Services) -> HealthResponse:
    return HealthResponse(
        status="ok", provider=svc.provider_name, model_loaded=svc.model_loaded, documents=svc.documents
    )


@router.post("/v1/sync")
async def sync(body: SyncRequest, svc: Services) -> SyncResponse:
    try:
        inspect_payload(body)
    except PrivacyViolation as exc:
        raise HTTPException(status_code=422, detail="payload rejected by privacy guard") from exc
    svc.store.add(body.moflin_id, body.device_day, body.snapshots)
    svc.store.set_health(body.moflin_id, body.health.battery_pct, body.health.shell_temp_c)
    return SyncResponse(accepted=len(body.snapshots), device_day=body.device_day)


@router.get("/v1/moflins/{moflin_id}/trajectory")
@privacy_schema_guard
async def trajectory(moflin_id: Moflin, svc: Services, days: int = 7) -> Trajectory:
    try:
        return inspect_mofbrain_latent_trajectory(
            svc.store, TrajectoryRequest(moflin_id=moflin_id, days=max(1, min(days, 50)))
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="unknown moflin") from exc


@router.get("/v1/moflins/{moflin_id}/diary/stream")
async def diary_stream(moflin_id: Moflin, svc: Services) -> EventSourceResponse:
    try:
        result = await svc.agent.run(moflin_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="unknown moflin") from exc
    return EventSourceResponse(diary_events(result))
