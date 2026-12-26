"""Pydantic models for bus payloads (discriminated union, ``extra='forbid'``)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SnapshotModel(Strict):
    ts: datetime
    va: tuple[float, float]
    personality: tuple[float, float, float, float]
    familiarity: float | None = Field(default=None, ge=-1.0, le=1.0)
    gesture: str = Field(max_length=64, pattern=r"^[a-z0-9_+]+$")
    event: str = Field(max_length=32, pattern=r"^[a-z_]+$")


class Health(Strict):
    battery_pct: int = Field(ge=0, le=100)
    shell_temp_c: float = Field(ge=-20.0, le=80.0)


MoflinId = Annotated[str, Field(pattern=r"^MF-[A-Z0-9]{5}$")]


class SnapshotEvent(Strict):
    kind: Literal["snapshot"]
    moflin_id: MoflinId
    device_day: int = Field(ge=1, le=10_000)
    snapshot: SnapshotModel


class HealthEvent(Strict):
    kind: Literal["health"]
    moflin_id: MoflinId
    battery_pct: int = Field(ge=0, le=100)
    shell_temp_c: float


class DiaryRequested(Strict):
    kind: Literal["diary_requested"]
    moflin_id: MoflinId
    day: int


BusEvent = Annotated[SnapshotEvent | HealthEvent | DiaryRequested, Field(discriminator="kind")]
BUS_EVENT: TypeAdapter[SnapshotEvent | HealthEvent | DiaryRequested] = TypeAdapter(BusEvent)


class SyncRequest(Strict):
    """Decrypted body of ``POST /v1/sync``. There is no audio or text field by design."""

    moflin_id: MoflinId
    device_day: int = Field(ge=1, le=10_000)
    fw: str = Field(max_length=32, pattern=r"^[a-z0-9\-.]+$")
    snapshots: list[SnapshotModel] = Field(min_length=1, max_length=5_000)
    health: Health
