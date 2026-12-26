"""Protocol boundaries: engine, actuator, retriever, transport and LLM provider."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel

from mofmind.bus.topics import Topic
from mofmind.domain.snapshots import GesturePrimitive, LatentSnapshot

FloatArray = npt.NDArray[np.float32]


@dataclass(slots=True, frozen=True)
class Observation:
    """One episode worth of sensor features. No audio, no text."""

    ts_ms: int
    day: int
    event: str
    touch: FloatArray  # [64, 64]
    prosody: FloatArray  # [128], all zeros when no voice
    lux: float
    noise_db: float
    posture: str
    hour: float
    gap_min: float


@dataclass(slots=True, frozen=True)
class StepResult:
    snapshot: LatentSnapshot
    gesture: GesturePrimitive
    logits: FloatArray


@dataclass(slots=True, frozen=True)
class Message:
    role: str
    content: str


@dataclass(slots=True, frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True, frozen=True)
class LLMResult:
    content: str
    parsed: BaseModel | None = None


@dataclass(slots=True, frozen=True)
class Hit:
    doc_id: str
    score: float
    body: str
    limits: dict[str, float] | None = None


@runtime_checkable
class LatentEngine(Protocol):
    def step(self, obs: Observation, state: LatentSnapshot) -> StepResult: ...


@runtime_checkable
class ActuatorDriver(Protocol):
    async def perform(self, gesture: GesturePrimitive) -> None: ...


@runtime_checkable
class Retriever(Protocol):
    def search(self, query: str, categories: Sequence[str] | None = None, k: int = 3) -> list[Hit]: ...


@runtime_checkable
class Transport(Protocol):
    async def publish(self, topic: Topic, payload: bytes) -> None: ...
    def subscribe(self, topic: Topic) -> AsyncIterator[bytes]: ...


class LLMProvider(ABC):
    @abstractmethod
    async def complete(
        self,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec] = (),
        response_model: type[BaseModel] | None = None,
    ) -> LLMResult: ...
