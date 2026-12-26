"""Context tokens ``[N, 4, 64]``: light, posture/sensor flags, familiarity (filled in graph), time."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from mofmind.domain.snapshots import EVENTS

N_TOKENS = 4
WIDTH = 64
# Sensor-observable categories (IMU / microphone level). Touch classes are NOT given to the model:
# it has to read them from the pressure frames.
CATEGORIES = ("touch", "startle_noise", "upside_down_flip", "picked_up", "set_down")

Arr = npt.NDArray[Any]


def event_category(event_code: Arr) -> Arr:
    lookup = np.array([CATEGORIES.index(e) if e in CATEGORIES else 0 for e in EVENTS])
    return np.asarray(lookup[event_code])


def build_context(
    event_code: Arr, lux: Arr, noise_db: Arr, posture_code: Arr, hour: Arr, gap_min: Arr, day: Arr
) -> npt.NDArray[np.float32]:
    n = len(event_code)
    out = np.zeros((n, N_TOKENS, WIDTH), dtype=np.float32)
    rows = np.arange(n)
    out[:, 0, 0] = np.log1p(lux) / 7.0
    out[:, 0, 1] = (np.asarray(noise_db) - 50.0) / 20.0
    out[rows, 1, posture_code.astype(np.int64)] = 1.0
    out[rows, 1, 4 + event_category(event_code.astype(np.int64))] = 1.0
    angle = 2 * np.pi * np.asarray(hour) / 24.0
    out[:, 3, 0] = np.sin(angle)
    out[:, 3, 1] = np.cos(angle)
    out[:, 3, 2] = np.log1p(gap_min) / 7.0
    out[:, 3, 3] = np.asarray(day) / 50.0
    out[:, 3, 4] = (np.asarray(hour) >= 21) | (np.asarray(hour) < 6)
    return out
