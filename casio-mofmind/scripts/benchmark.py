"""System SLAs: slots memory, BLE latency, bus drops, sync-to-diary latency, replay RAM."""

from __future__ import annotations

import asyncio
import json
import os
import platform
import sys
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np

from mofmind.agents.graph import MofLifeAgent
from mofmind.agents.providers.fake import FakeProvider
from mofmind.agents.tools import TrajectoryStore
from mofmind.api.streaming import diary_events
from mofmind.bus.ble_link import BleLink, decode_event
from mofmind.bus.event_bus import EventBus
from mofmind.bus.topics import Topic
from mofmind.core.metrics import Metrics
from mofmind.core.paths import MODELS, REPORTS, STORE
from mofmind.data.replay import iter_replay
from mofmind.domain.events import SnapshotEvent
from mofmind.domain.snapshots import LatentSnapshot
from mofmind.models.export import benchmark
from mofmind.rag.retriever import build_retriever
from mofmind.runtime.emulator import Device, load_households
from mofmind.runtime.enrolment import enrol


@dataclass(frozen=True)
class DictSnapshot:
    ts_ms: int
    valence: float
    arousal: float
    personality: tuple[float, float, float, float]
    familiarity: float | None
    day: int


def memory(n: int = 1_000_000) -> dict[str, float]:
    out = {}
    persona = (0.25, 0.25, 0.25, 0.25)
    for label, cls in (("slots", LatentSnapshot), ("dict", DictSnapshot)):
        tracemalloc.start()
        items = [cls(i, 0.1, 0.2, persona, 0.5, 1) for i in range(n)]
        out[f"{label}_bytes_per_object"] = tracemalloc.get_traced_memory()[0] / n
        tracemalloc.stop()
        one = items[0]
        out[f"{label}_getsizeof"] = sys.getsizeof(one) + (
            sys.getsizeof(one.__dict__) if hasattr(one, "__dict__") else 0
        )
        del items
    return out


async def ble(events: list[SnapshotEvent]) -> dict[str, float]:
    metrics = Metrics()
    bus = EventBus(maxsize=len(events) + 1, metrics=metrics)
    queue = bus.subscribe(Topic.LATENT_SNAPSHOT)
    link = BleLink(bus, os.urandom(32), seed=50, metrics=metrics)
    times = []
    for event in events:
        start = time.perf_counter()
        await link.publish_event(event)
        decode_event(queue.get_nowait())
        times.append((time.perf_counter() - start) * 1000)
    return {
        "messages": len(events),
        "p50_ms": float(np.percentile(times, 50)),
        "p95_ms": float(np.percentile(times, 95)),
        "chunks_sent": metrics.counters["ble.chunks_sent"],
        "chunks_lost": metrics.counters["ble.chunks_lost"],
        "parity_repairs": metrics.counters["ble.parity_repairs"],
        "retries": metrics.counters["ble.retries"],
    }


async def bus_load() -> dict[str, float]:
    metrics = Metrics()
    bus = EventBus(maxsize=256, metrics=metrics)
    fast = bus.subscribe(Topic.DEVICE_HEALTH)

    async def consume() -> None:
        while True:
            await fast.get()

    consumer = asyncio.create_task(consume())
    start = time.perf_counter()
    for _ in range(20_000):
        await bus.publish(Topic.DEVICE_HEALTH, b"x" * 200)
    rate = 20_000 / (time.perf_counter() - start)
    consumer.cancel()

    stuck = Metrics()
    slow = EventBus(maxsize=8, metrics=stuck)
    slow.subscribe(Topic.DEVICE_HEALTH)  # nobody reads
    start = time.perf_counter()
    for _ in range(40):
        await slow.publish(Topic.DEVICE_HEALTH, b"x", timeout=0.02)
    return {
        "throughput_msg_s": rate,
        "stuck_published": stuck.counters["published.device.health"],
        "stuck_dropped": stuck.counters["dropped.device.health"],
        "stuck_seconds": time.perf_counter() - start,
    }


async def end_to_end(
    households: int = 20, concurrency: int = 50
) -> tuple[dict[str, Any], list[SnapshotEvent]]:
    """Device loop -> privacy-checked sync -> agent -> first SSE token, on the offline provider."""
    retriever = build_retriever()
    store = TrajectoryStore()
    agent = MofLifeAgent(store, retriever, FakeProvider())
    events: list[SnapshotEvent] = []
    step_times: list[float] = []
    for house in load_households(STORE, "test", households):
        device = Device(house, MODELS, first_day=44)
        engine_step = device.machine.engine.step

        def timed(obs: Any, state: Any, _step: Any = engine_step) -> Any:
            start = time.perf_counter_ns()
            result = _step(obs, state)
            step_times.append((time.perf_counter_ns() - start) / 1e6)
            return result

        device.machine.engine.step = timed  # type: ignore[method-assign]
        for day in range(44, 51):
            snapshots = await device.run_day(day)
            if snapshots:
                store.add(house.moflin_id, day, snapshots)
                events.extend(
                    SnapshotEvent(kind="snapshot", moflin_id=house.moflin_id, device_day=day, snapshot=s)
                    for s in snapshots[:3]
                )

    ids = [f"MF-{h:05d}" for h in range(140, 140 + households)]

    async def one(moflin: str, start: float) -> tuple[float, float]:
        result = await agent.run(moflin)
        approved = time.perf_counter() - start
        await anext(diary_events(result))
        return time.perf_counter() - start, approved

    start = time.perf_counter()
    timings = await asyncio.gather(*(one(ids[i % len(ids)], start) for i in range(concurrency)))
    first, approved = np.array(timings).T
    enrol_start = time.perf_counter()
    house = next(load_households(STORE, "test", 1))
    from mofmind.models.export import session

    encoder = session(MODELS / "prosody_encoder.onnx")
    enrol_start = time.perf_counter()
    enrol(lambda x: encoder.run(None, {"prosody": x})[0], house.enrolment)
    return (
        {
            "households": households,
            "concurrency": concurrency,
            "first_token_p95_s": float(np.percentile(first, 95)),
            "approved_p95_s": float(np.percentile(approved, 95)),
            "device_step_p95_ms": float(np.percentile(step_times, 95)),
            "device_steps": len(step_times),
            "enrolment_ms": (time.perf_counter() - enrol_start) * 1000,
        },
        events,
    )


def replay_ram() -> dict[str, float]:
    import pyarrow as pa

    tracemalloc.start()
    rows = 0
    for batch in iter_replay(STORE / "replay" / "train.parquet", 16, 48):
        rows += int(batch["mask"].sum())
    peak = tracemalloc.get_traced_memory()[1] / 2**20
    tracemalloc.stop()
    arrow = pa.default_memory_pool().max_memory() / 2**20
    return {"episodes_streamed": rows, "peak_python_mb": peak, "peak_arrow_pool_mb": arrow}


async def main() -> None:
    result: dict[str, Any] = {"machine": f"{platform.processor()} / Python {platform.python_version()}"}
    result["end_to_end"], events = await end_to_end()
    result["onnx_fp32"] = benchmark(MODELS / "mofbrain.onnx")
    result["onnx_int8"] = benchmark(MODELS / "mofbrain.int8.onnx")
    result["ble"] = await ble(events[:200])
    result["bus"] = await bus_load()
    result["replay"] = replay_ram()
    result["memory"] = memory()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "perf.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    asyncio.run(main())
