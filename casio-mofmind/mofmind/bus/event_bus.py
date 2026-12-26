"""Async pub-sub with bounded queues: backpressure first, then drop, never block."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator

from mofmind.bus.topics import Topic
from mofmind.core.metrics import METRICS, Metrics


class EventBus:
    def __init__(self, maxsize: int = 256, metrics: Metrics = METRICS) -> None:
        self._subs: dict[Topic, list[asyncio.Queue[bytes]]] = defaultdict(list)
        self._maxsize = maxsize
        self.metrics = metrics

    def subscribe(self, topic: Topic) -> asyncio.Queue[bytes]:
        q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=self._maxsize)
        self._subs[topic].append(q)
        return q

    async def publish(self, topic: Topic, payload: bytes, *, timeout: float = 0.2) -> None:
        for q in self._subs[topic]:
            try:
                await asyncio.wait_for(q.put(payload), timeout)  # backpressure
                self.metrics.inc(f"published.{topic}")
            except TimeoutError:
                self.metrics.inc(f"dropped.{topic}")  # never block the robot loop

    async def stream(self, topic: Topic) -> AsyncIterator[bytes]:
        q = self.subscribe(topic)
        while True:
            yield await q.get()
