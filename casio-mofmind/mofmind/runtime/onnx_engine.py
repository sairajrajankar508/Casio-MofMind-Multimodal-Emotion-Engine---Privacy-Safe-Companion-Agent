"""On-device engine (ONNX Runtime) and the gesture sampler it shares with the torch engine."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from mofmind.core.decorators import latency_budget_ms
from mofmind.core.protocols import Observation, StepResult
from mofmind.domain.snapshots import EVENTS, GESTURES, POSTURES, GesturePrimitive, LatentSnapshot
from mofmind.features.context import build_context
from mofmind.models.heads import exploration_temperature

Arr = npt.NDArray[Any]
REPEAT_PENALTY = 0.7
STRESS_EVENTS = ("rough_handling", "startle_noise", "upside_down_flip")


class GestureSampler:
    """Temperature sampling with a penalty on the last three gestures."""

    def __init__(self, seed: int = 50) -> None:
        self.rng = np.random.default_rng(seed)
        self.recent: deque[int] = deque(maxlen=3)

    def probabilities(self, logits: Arr) -> Arr:
        z = logits.astype(np.float64).copy()
        for index in self.recent:
            z[index] -= REPEAT_PENALTY
        z -= z.max()
        p = np.exp(z)
        return np.asarray(p / p.sum())

    def sample(self, logits: Arr) -> GesturePrimitive:
        p = self.probabilities(logits)
        index = int(self.rng.choice(len(p), p=p))
        self.recent.append(index)
        return GesturePrimitive(GESTURES[index], float(p[index]))


def observation_inputs(obs: Observation) -> dict[str, Arr]:
    one = np.ones(1)
    context = build_context(
        one * EVENTS.index(obs.event),
        one * obs.lux,
        one * obs.noise_db,
        one * POSTURES.index(obs.posture),
        one * obs.hour,
        one * obs.gap_min,
        one * obs.day,
    )
    return {
        "touch": obs.touch[None].astype(np.float32),
        "context": context,
        "prosody": obs.prosody[None].astype(np.float32),
        "day": np.array([obs.day], dtype=np.float32),
    }


class OnnxEngine:
    """Implements ``LatentEngine``; keeps the GRU state between episodes."""

    def __init__(self, model: Path, centroid: Arr, hidden: int = 96, seed: int = 50) -> None:
        from mofmind.models.export import session

        self.session = session(model)
        self.centroid = centroid.reshape(1, -1).astype(np.float32)
        self.h = np.zeros((1, 1, hidden), dtype=np.float32)
        self.sampler = GestureSampler(seed)
        self.stress = 0.0

    @latency_budget_ms(15)
    def step(self, obs: Observation, state: LatentSnapshot) -> StepResult:
        self.stress = 0.8 * self.stress + 0.2 * (obs.event in STRESS_EVENTS)
        tau = exploration_temperature(state.personality[2], self.stress)
        feeds = observation_inputs(obs)
        feeds |= {
            "centroid": self.centroid,
            "h_prev": self.h,
            "pi_prev": np.array([state.personality], dtype=np.float32),
            "tau": np.array([tau], dtype=np.float32),
        }
        va, pi, logits, self.h, familiarity = self.session.run(None, feeds)
        voiced = bool(np.abs(obs.prosody).sum() > 0)
        snapshot = LatentSnapshot(
            ts_ms=obs.ts_ms,
            valence=float(va[0, 0]),
            arousal=float(va[0, 1]),
            personality=tuple(float(x) for x in pi[0]),  # type: ignore[arg-type]
            familiarity=float(np.clip(familiarity[0], -1, 1)) if voiced else None,
            day=obs.day,
        )
        return StepResult(snapshot, self.sampler.sample(logits[0]), logits[0])
