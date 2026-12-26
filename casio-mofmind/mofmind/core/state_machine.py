"""Hierarchical Moflin state machine: it decides *when* to call engine and actuator.

Awake -> {Idle, Engaged -> {Play, Soothe}, Startled}; Sleep; LowBattery.
"""

from __future__ import annotations

from enum import StrEnum

from mofmind.core.protocols import ActuatorDriver, LatentEngine, Observation, StepResult
from mofmind.domain.snapshots import LatentSnapshot


class State(StrEnum):
    IDLE = "awake.idle"
    PLAY = "awake.engaged.play"
    SOOTHE = "awake.engaged.soothe"
    STARTLED = "awake.startled"
    SLEEP = "sleep"
    LOW_BATTERY = "low_battery"

    def within(self, parent: str) -> bool:
        return self.value == parent or self.value.startswith(parent + ".")


SOOTHING = {"stroke_head", "hug"}
PLAYFUL = {"pat_tap", "play", "picked_up"}
STARTLING = {"rough_handling", "startle_noise", "upside_down_flip"}
LOW_BATTERY_PCT = 15
MAX_SHELL_TEMP_C = 40.0


class MoflinStateMachine:
    def __init__(self, engine: LatentEngine, actuator: ActuatorDriver, initial: LatentSnapshot) -> None:
        self.engine = engine
        self.actuator = actuator
        self.snapshot = initial
        self.state = State.IDLE

    def next_state(self, obs: Observation, battery_pct: int, shell_temp_c: float) -> State:
        if battery_pct < LOW_BATTERY_PCT or shell_temp_c >= MAX_SHELL_TEMP_C:
            return State.LOW_BATTERY
        if obs.event in STARTLING:
            return State.STARTLED
        if obs.event in SOOTHING:
            return State.SOOTHE
        if obs.event in PLAYFUL:
            return State.PLAY
        if obs.lux < 5 and (obs.hour >= 22 or obs.hour < 6):
            return State.SLEEP
        return State.IDLE

    async def handle(
        self, obs: Observation, battery_pct: int = 100, shell_temp_c: float = 30.0
    ) -> StepResult | None:
        """Transition, then run the engine unless the device must rest."""
        self.state = self.next_state(obs, battery_pct, shell_temp_c)
        if self.state in (State.LOW_BATTERY, State.SLEEP):
            return None
        result = self.engine.step(obs, self.snapshot)
        self.snapshot = result.snapshot
        await self.actuator.perform(result.gesture)
        return result
