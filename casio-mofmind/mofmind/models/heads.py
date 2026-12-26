"""Emotion, gated personality and gesture-policy heads."""

from __future__ import annotations

import torch
from torch import Tensor, nn

GATE_MAX = 0.10
GATE_DECAY_DAYS = 30.0


def gate_max(day: Tensor) -> Tensor:
    """Upper bound of the personality gate; shrinks with age."""
    return GATE_MAX * torch.exp(-day / GATE_DECAY_DAYS)


class EmotionHead(nn.Module):
    """``tanh(W h + A pi)``: the ``A pi`` term is the learnable resting emotion a(pi)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.state = nn.Linear(hidden, 2)
        self.attractor = nn.Linear(4, 2, bias=False)

    def forward(self, h: Tensor, persona: Tensor) -> Tensor:
        return torch.tanh(self.state(h) + self.attractor(persona))


class PersonalityHead(nn.Module):
    """``pi_t = (1 - g) pi_prev + g softmax(W h)`` with ``g = sigmoid(w h) * g_max(day)``."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.gate = nn.Linear(hidden, 1)
        self.target = nn.Linear(hidden, 4)
        nn.init.constant_(self.gate.bias, -2.0)

    def forward(self, states: Tensor, pi_prev: Tensor, day: Tensor) -> Tensor:
        """``states [B, S, H]``, ``pi_prev [B, 4]``, ``day [B, S]`` -> ``[B, S, 4]``."""
        gates = torch.sigmoid(self.gate(states).squeeze(-1)) * gate_max(day)
        targets = torch.softmax(self.target(states), dim=-1)
        current = pi_prev
        out: list[Tensor] = []
        for t in range(states.shape[1]):
            g = gates[:, t : t + 1]
            current = (1.0 - g) * current + g * targets[:, t]
            out.append(current)
        return torch.stack(out, dim=1)


class PolicyHead(nn.Module):
    def __init__(self, hidden: int, mlp: bool = False) -> None:
        super().__init__()
        width = hidden + 2 + 4
        self.net: nn.Module = (
            nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Linear(64, 12)) if mlp else nn.Linear(width, 12)
        )

    def forward(self, h: Tensor, va: Tensor, persona: Tensor, tau: Tensor) -> Tensor:
        out: Tensor = self.net(torch.cat([h, va, persona], dim=-1))
        return out / tau


def exploration_temperature(energetic: float, stress: float, base: float = 1.0) -> float:
    """``tau = clip(tau0 (1 + 0.4 pi_energetic - 0.3 stress), 0.5, 1.5)``."""
    return min(1.5, max(0.5, base * (1.0 + 0.4 * energetic - 0.3 * stress)))
