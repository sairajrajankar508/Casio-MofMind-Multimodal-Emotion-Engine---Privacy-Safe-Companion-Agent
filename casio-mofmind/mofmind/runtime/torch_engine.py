"""Same ``LatentEngine`` contract on PyTorch, for training-time debugging."""

from __future__ import annotations

import numpy as np
import torch

from mofmind.core.protocols import Observation, StepResult
from mofmind.domain.snapshots import LatentSnapshot
from mofmind.models.heads import exploration_temperature
from mofmind.models.network import MofBrainNet, StepGraph
from mofmind.runtime.onnx_engine import STRESS_EVENTS, Arr, GestureSampler, observation_inputs


class TorchEngine:
    def __init__(self, net: MofBrainNet, centroid: Arr, seed: int = 50) -> None:
        self.graph = StepGraph(net).eval()
        self.centroid = torch.from_numpy(centroid.reshape(1, -1).astype(np.float32))
        self.h = torch.zeros(1, 1, net.config.hidden)
        self.sampler = GestureSampler(seed)
        self.stress = 0.0

    @torch.no_grad()
    def step(self, obs: Observation, state: LatentSnapshot) -> StepResult:
        self.stress = 0.8 * self.stress + 0.2 * (obs.event in STRESS_EVENTS)
        tau = exploration_temperature(state.personality[2], self.stress)
        x = {k: torch.from_numpy(v) for k, v in observation_inputs(obs).items()}
        va, pi, logits, self.h, familiarity = self.graph(
            x["touch"],
            x["context"],
            x["prosody"],
            self.centroid,
            self.h,
            torch.tensor([state.personality], dtype=torch.float32),
            x["day"],
            torch.tensor([tau], dtype=torch.float32),
        )
        voiced = bool(np.abs(obs.prosody).sum() > 0)
        values = logits[0].numpy()
        snapshot = LatentSnapshot(
            ts_ms=obs.ts_ms,
            valence=float(va[0, 0]),
            arousal=float(va[0, 1]),
            personality=tuple(float(v) for v in pi[0]),  # type: ignore[arg-type]
            familiarity=max(-1.0, min(1.0, float(familiarity[0]))) if voiced else None,
            day=obs.day,
        )
        return StepResult(snapshot, self.sampler.sample(values), values)
