"""NumPy prototypes of Section 5 (the PyTorch versions live in ``models/``)."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import numpy.typing as npt

Arr = npt.NDArray[Any]
TAU_MIN = np.array([20.0, 6.0])  # valence, arousal


def l2_normalise(x: Arr, eps: float = 1e-8) -> Arr:
    return cast(Arr, x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps))


def triplet_loss(a: Arr, p: Arr, n: Arr, margin: float = 0.3) -> Arr:
    gap = np.linalg.norm(a - p, axis=-1) - np.linalg.norm(a - n, axis=-1)
    return cast(Arr, np.maximum(0.0, gap + margin))


def softmax_temperature(z: Arr, tau: float) -> Arr:
    """Stable for tiny ``tau`` because the maximum is subtracted first."""
    scaled = (z - z.max(axis=-1, keepdims=True)) / max(tau, 1e-6)
    e = np.exp(scaled)
    return np.asarray(e / e.sum(axis=-1, keepdims=True))


def homeostasis_decay(e: Arr, attractor: Arr, dt_min: float | Arr, tau: Arr = TAU_MIN) -> Arr:
    """``e(t+dt) = a + (e(t) - a) exp(-dt / tau)``."""
    out: Arr = attractor + (e - attractor) * np.exp(-np.asarray(dt_min)[..., None] / tau)
    return np.asarray(out)


def kl(p: Arr, q: Arr, eps: float = 1e-6) -> float:
    """``KL(p || q)`` with clamping; not symmetric."""
    p = np.clip(p, eps, None)
    q = np.clip(q, eps, None)
    p, q = p / p.sum(), q / q.sum()
    return float(np.sum(p * np.log(p / q)))
