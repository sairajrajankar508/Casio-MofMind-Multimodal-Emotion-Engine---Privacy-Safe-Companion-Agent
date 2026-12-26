from __future__ import annotations

import asyncio
import os

import pytest

from mofmind.bus.ble_link import MTU, BleLink, LinkConfig, LinkError, chunk, reassemble
from mofmind.bus.event_bus import EventBus
from mofmind.bus.topics import Topic
from mofmind.core.metrics import Metrics
from mofmind.domain.events import HealthEvent

FAST = LinkConfig(delay_min_s=0.0, delay_max_s=0.0, loss=0.0)


async def test_backpressure_drops_without_blocking() -> None:
    metrics = Metrics()
    bus = EventBus(maxsize=1, metrics=metrics)
    queue = bus.subscribe(Topic.DEVICE_HEALTH)
    loop = asyncio.get_running_loop()
    start = loop.time()
    for _ in range(3):
        await bus.publish(Topic.DEVICE_HEALTH, b"x", timeout=0.02)
    assert loop.time() - start < 0.5
    assert metrics.counters["dropped.device.health"] == 2 and queue.qsize() == 1


async def test_stream_yields_published() -> None:
    bus = EventBus()
    stream = bus.stream(Topic.APP_REQUEST)
    task = asyncio.ensure_future(anext(stream))
    await asyncio.sleep(0)
    await bus.publish(Topic.APP_REQUEST, b"hi")
    assert await task == b"hi"


def test_chunking_respects_mtu() -> None:
    blob = os.urandom(500)
    parts = chunk(blob)
    assert all(len(p) + 2 <= MTU for p in parts) and reassemble(parts) == blob
    with pytest.raises(LinkError):
        chunk(os.urandom(6000))


async def test_lossy_link_delivers_encrypted_events() -> None:
    metrics = Metrics()
    bus = EventBus(metrics=metrics)
    queue = bus.subscribe(Topic.DEVICE_HEALTH)
    link = BleLink(
        bus, os.urandom(32), LinkConfig(0.0, 0.0, loss=0.15, max_retries=20), seed=3, metrics=metrics
    )
    event = HealthEvent(kind="health", moflin_id="MF-7Q2K9", battery_pct=41, shell_temp_c=33.8)
    for _ in range(30):
        await link.publish_event(event)
    assert queue.qsize() == 30
    assert metrics.counters["ble.retries"] > 0 and metrics.counters["ble.parity_repairs"] > 0
    assert b"battery_pct" in queue.get_nowait()


async def test_dead_link_raises_and_bad_key() -> None:
    link = BleLink(EventBus(), os.urandom(16), LinkConfig(0, 0, loss=1.0, max_retries=1))
    with pytest.raises(LinkError):
        await link.publish(Topic.DEVICE_HEALTH, b"abc")
    with pytest.raises(ValueError):
        BleLink(EventBus(), b"short")


def test_metrics_percentile() -> None:
    metrics = Metrics()
    assert metrics.percentile("x", 95) == 0.0
    for v in range(101):
        metrics.observe("x", v)
    assert metrics.percentile("x", 95) == 95
