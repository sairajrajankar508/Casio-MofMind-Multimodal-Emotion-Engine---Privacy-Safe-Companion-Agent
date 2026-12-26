"""Owner enrolment (10 clips -> centroid), atomic storage and EMA re-enrolment."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from mofmind.core.decorators import atomic_checkpoint, latency_budget_ms

Arr = npt.NDArray[np.float32]
Encoder = Callable[[Arr], Arr]


def unit(x: Arr) -> Arr:
    return np.asarray(x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8), dtype=np.float32)


@latency_budget_ms(200)
def enrol(encoder: Encoder, clips: Arr) -> Arr:
    """Mean of L2-normalised embeddings, re-normalised."""
    if clips.ndim != 2 or len(clips) == 0:
        raise ValueError("enrolment needs a non-empty [n, 128] array")
    return unit(unit(encoder(clips)).mean(axis=0))


def update_centroid(
    centroid: Arr,
    embedding: Arr,
    rate: float = 0.05,
    min_similarity: float = 0.6,
    anchor: Arr | None = None,
    max_drift: float = 0.2,
) -> tuple[Arr, bool]:
    """EMA adaptation that refuses unfamiliar samples and bounds drift from the enrolled anchor."""
    z = unit(embedding)
    if float(z @ centroid) < min_similarity:
        return centroid, False
    candidate = unit((1 - rate) * centroid + rate * z)
    reference = centroid if anchor is None else anchor
    if 1.0 - float(candidate @ reference) > max_drift:
        return centroid, False
    return candidate, True


@atomic_checkpoint
def save_centroid(path: Any, centroid: Arr) -> None:
    with Path(path).open("wb") as fh:
        np.save(fh, centroid)


def load_centroid(path: Path) -> Arr:
    return np.asarray(np.load(path), dtype=np.float32)
