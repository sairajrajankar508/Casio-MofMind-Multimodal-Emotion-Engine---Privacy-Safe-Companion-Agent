"""Simulated head servo and chirp driver."""

from __future__ import annotations

import asyncio

from mofmind.domain.snapshots import GesturePrimitive


class SimulatedActuator:
    def __init__(self, duration_s: float = 0.0) -> None:
        self.duration_s = duration_s
        self.history: list[str] = []

    async def perform(self, gesture: GesturePrimitive) -> None:
        await asyncio.sleep(self.duration_s)
        channel = "chirp" if gesture.name.startswith("chirp_") else "servo"
        self.history.append(f"{channel}:{gesture.name}")
