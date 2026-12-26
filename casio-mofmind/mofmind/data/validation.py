"""Pandera schemas and the store-level privacy check."""

from __future__ import annotations

from pathlib import Path

import pandera.pandas as pa
import pyarrow.parquet as pq

from mofmind.core.paths import STORE
from mofmind.domain.snapshots import EVENTS, GESTURES, POSTURES

FORBIDDEN_COLUMN_PARTS = ("transcript", "text", "word", "audio", "utterance", "sentence", "waveform")

EPISODES = pa.DataFrameSchema(
    {
        "episode_id": pa.Column(str, unique=True),
        "household_id": pa.Column(int),
        "day": pa.Column(int, pa.Check.in_range(1, 50)),
        "event": pa.Column(str, pa.Check.isin(EVENTS)),
        "posture": pa.Column(str, pa.Check.isin(POSTURES)),
        "target_gesture": pa.Column(str, pa.Check.isin(GESTURES)),
        "reward": pa.Column(float, pa.Check.in_range(-1.0, 1.0)),
        "va_v": pa.Column(float, pa.Check.in_range(-1.0, 1.0)),
        "va_a": pa.Column(float, pa.Check.in_range(-1.0, 1.0)),
    },
    coerce=True,
)


def privacy_column_violations(store: Path = STORE) -> list[str]:
    """Names of columns (in any Parquet file) that look like text or audio."""
    bad: list[str] = []
    for path in sorted(store.rglob("*.parquet")):
        for name in pq.read_schema(path).names:
            if any(part in name.lower() for part in FORBIDDEN_COLUMN_PARTS):
                bad.append(f"{path.name}:{name}")
    return bad
