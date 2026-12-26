"""Device emulator: replays a held-out household through the engine and the BLE link."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mofmind.core.paths import MODELS, STORE
from mofmind.core.protocols import Observation
from mofmind.core.state_machine import MoflinStateMachine
from mofmind.domain.events import Health, SnapshotModel, SyncRequest
from mofmind.domain.snapshots import LatentSnapshot
from mofmind.features.prosody import feature_columns
from mofmind.features.tactile import load_frames
from mofmind.runtime.actuator_sim import SimulatedActuator
from mofmind.runtime.enrolment import enrol
from mofmind.runtime.onnx_engine import OnnxEngine

JST = timezone(timedelta(hours=9))
NEGLECT_HOURS = 6


@dataclass(slots=True)
class Household:
    """Test-household inputs loaded from the store."""

    household_id: int
    episodes: pd.DataFrame
    frames: dict[str, Any]
    prosody: dict[str, Any]
    enrolment: Any  # [10, 128]

    @property
    def moflin_id(self) -> str:
        return f"MF-{self.household_id:05d}"


def load_households(
    store: Path = STORE, split: str = "test", limit: int | None = None
) -> Iterator[Household]:
    households = pd.read_parquet(store / "households.parquet")
    chosen = households.loc[households["split"] == split, "household_id"].tolist()[:limit]
    episodes = pd.read_parquet(
        store / "interaction_episodes.parquet", filters=[("household_id", "in", chosen)]
    )
    ids, frames = load_frames(store)
    lookup = {i: frames[n] for n, i in enumerate(ids)}
    table = pd.read_parquet(store / "owners_and_strangers_prosody.parquet")
    vectors = dict(zip(table["clip_id"], table[feature_columns(table)].to_numpy(np.float32), strict=True))
    enrolment = pd.read_parquet(store / "enrolment.parquet")
    for house in chosen:
        clips = enrolment.loc[enrolment["household_id"] == house, "clip_id"]
        yield Household(
            house,
            episodes[episodes["household_id"] == house].sort_values("start_ts"),
            lookup,
            vectors,
            np.stack([vectors[c] for c in clips]),
        )


def observations(house: Household, day: int) -> Iterator[Observation]:
    rows = house.episodes[house.episodes["day"] == day]
    previous: pd.Timestamp | None = None
    for row in rows.to_dict("records"):
        start: pd.Timestamp = row["start_ts"]
        gap = 600.0 if previous is None else (start - previous).total_seconds() / 60
        previous = start
        yield Observation(
            ts_ms=int(start.replace(tzinfo=JST).timestamp() * 1000),
            day=day,
            event=str(row["event"]),
            touch=house.frames.get(row["touch_id"], np.zeros((64, 64), np.float32)),
            prosody=house.prosody.get(row["clip_id"], np.zeros(128, np.float32)),
            lux=float(row["lux"]),
            noise_db=float(row["noise_db"]),
            posture=str(row["posture"]),
            hour=start.hour + start.minute / 60,
            gap_min=gap,
        )


class Device:
    """Enrolled Moflin running on ONNX Runtime."""

    def __init__(self, house: Household, models: Path = MODELS, first_day: int = 1) -> None:
        from mofmind.models.export import session

        encoder = session(models / "prosody_encoder.onnx")
        centroid = enrol(lambda x: encoder.run(None, {"prosody": x})[0], house.enrolment)
        start = LatentSnapshot(0, 0.0, 0.0, (0.25, 0.25, 0.25, 0.25), None, first_day)
        self.house = house
        self.actuator = SimulatedActuator()
        self.machine = MoflinStateMachine(
            OnnxEngine(models / "mofbrain.onnx", centroid), self.actuator, start
        )
        self.battery = 100

    async def run_day(self, day: int) -> list[SnapshotModel]:
        out: list[SnapshotModel] = []
        last: datetime | None = None
        for obs in observations(self.house, day):
            moment = datetime.fromtimestamp(obs.ts_ms / 1000, UTC).astimezone(JST)
            snap = self.machine.snapshot
            if last is not None and 7 <= last.hour < 16 and (moment - last) >= timedelta(hours=NEGLECT_HOURS):
                out.append(
                    SnapshotModel(
                        ts=last + timedelta(hours=NEGLECT_HOURS),
                        va=(round(snap.valence - 0.3, 3) if snap.valence > -0.7 else -1.0, -0.2),
                        personality=snap.personality,
                        familiarity=None,
                        gesture="curl_down",
                        event="neglect_window",
                    )
                )
            last = moment
            result = await self.machine.handle(obs, battery_pct=self.battery)
            if result is None:
                continue
            s = result.snapshot
            out.append(
                SnapshotModel(
                    ts=moment,
                    va=(round(s.valence, 3), round(s.arousal, 3)),
                    personality=tuple(round(p, 4) for p in s.personality),  # type: ignore[arg-type]
                    familiarity=None if s.familiarity is None else round(s.familiarity, 3),
                    gesture=result.gesture.name,
                    event=obs.event,
                )
            )
        return out

    def sync_request(self, day: int, snapshots: list[SnapshotModel], battery_pct: int = 41) -> SyncRequest:
        return SyncRequest(
            moflin_id=self.house.moflin_id,
            device_day=day,
            fw="mofbrain-onnx-v1",
            snapshots=snapshots,
            health=Health(battery_pct=battery_pct, shell_temp_c=33.8),
        )


async def push_days(url: str, days: int = 7, households: int = 1) -> None:
    """Run the emulator against a live cloud service over HTTP."""
    import httpx

    async with httpx.AsyncClient(base_url=url, timeout=60) as client:
        for _ in range(60):
            try:
                if (await client.get("/v1/health")).status_code == 200:
                    break
            except httpx.TransportError:
                await asyncio.sleep(1)
        for house in load_households(limit=households):
            device = Device(house, first_day=50 - days + 1)
            for day in range(50 - days + 1, 51):
                snapshots = await device.run_day(day)
                if snapshots:
                    body = device.sync_request(day, snapshots).model_dump(mode="json")
                    (await client.post("/v1/sync", json=body)).raise_for_status()
            print(f"synced {house.moflin_id}: {len(device.actuator.history)} gestures", flush=True)
