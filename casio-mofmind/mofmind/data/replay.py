"""Household-sharded replay store and padded ``[B, S, ...]`` batch generator."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mofmind.domain.snapshots import EVENTS, GESTURES, POSTURES, TRAITS

Arr = npt.NDArray[Any]
Batch = dict[str, Arr]
COLUMNS = (
    "household_id",
    "day",
    "touch_id",
    "clip_id",
    "event",
    "posture",
    "lux",
    "noise_db",
    "hour",
    "gap_min",
    "va_v",
    "va_a",
    "gesture",
    "reward",
    "pi_cheerful",
    "pi_shy",
    "pi_energetic",
    "pi_affectionate",
    "prev_cheerful",
    "prev_shy",
    "prev_energetic",
    "prev_affectionate",
)


def replay_frame(episodes: pd.DataFrame, milestones: pd.DataFrame) -> pd.DataFrame:
    """Integer-coded model inputs and targets per episode."""
    df = episodes.sort_values(["household_id", "start_ts"], kind="stable").reset_index(drop=True)
    ts = df["start_ts"]
    out = pd.DataFrame(
        {"household_id": df["household_id"].astype(np.int16), "day": df["day"].astype(np.int16)}
    )
    out["touch_id"] = df["touch_id"]
    out["clip_id"] = df["clip_id"]
    out["event"] = df["event"].astype(str).map({n: i for i, n in enumerate(EVENTS)}).astype(np.int8)
    out["posture"] = df["posture"].astype(str).map({n: i for i, n in enumerate(POSTURES)}).astype(np.int8)
    out["lux"] = df["lux"].astype(np.float32)
    out["noise_db"] = df["noise_db"].astype(np.float32)
    out["hour"] = (ts.dt.hour + ts.dt.minute / 60).astype(np.float32)
    gap = ts.groupby(df["household_id"]).diff().dt.total_seconds() / 60
    out["gap_min"] = gap.fillna(600.0).astype(np.float32)
    out["va_v"] = df["va_v"].astype(np.float32)
    out["va_a"] = df["va_a"].astype(np.float32)
    out["gesture"] = (
        df["target_gesture"].astype(str).map({n: i for i, n in enumerate(GESTURES)}).astype(np.int8)
    )
    out["reward"] = df["reward"].astype(np.float32)

    persona = milestones[["household_id", "day", *[f"p_{t}" for t in TRAITS]]]
    today = persona.rename(columns={f"p_{t}": f"pi_{t}" for t in TRAITS})
    yesterday = persona.assign(day=persona["day"] + 1).rename(columns={f"p_{t}": f"prev_{t}" for t in TRAITS})
    out = out.merge(
        today.astype({"household_id": np.int16, "day": np.int16}), on=["household_id", "day"], how="left"
    )
    out = out.merge(
        yesterday.astype({"household_id": np.int16, "day": np.int16}), on=["household_id", "day"], how="left"
    )
    for trait in TRAITS:
        out[f"prev_{trait}"] = out[f"prev_{trait}"].fillna(0.25).astype(np.float32)
    return out[list(COLUMNS)]


def write_shards(
    episodes: pd.DataFrame, milestones: pd.DataFrame, households: pd.DataFrame, out_dir: Path
) -> list[Path]:
    """One Parquet file per split, one row group per household."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frame = replay_frame(episodes, milestones)
    split = frame["household_id"].map(households.set_index("household_id")["split"])
    paths = []
    for name, part in frame.groupby(split, sort=False):
        path = out_dir / f"{name}.parquet"
        # Explicit string type: a leading null must not be inferred as a null-typed column.
        schema = pa.Schema.from_pandas(part.head(1), preserve_index=False)
        for column in ("touch_id", "clip_id"):
            schema = schema.set(schema.get_field_index(column), pa.field(column, pa.string()))
        with pq.ParquetWriter(path, schema) as writer:
            for _, group in part.groupby("household_id", sort=True):
                writer.write_table(pa.Table.from_pandas(group, schema=schema, preserve_index=False))
        paths.append(path)
    return paths


def pad_batch(households: Sequence[dict[str, Arr]], length: int) -> Batch:
    """Stack per-household windows into ``[B, length]`` arrays with a boolean ``mask``."""
    batch: Batch = {}
    for key in households[0]:
        first = households[0][key]
        fill: Any = None if first.dtype == object else 0
        out = np.full((len(households), length), fill, dtype=first.dtype)
        for i, house in enumerate(households):
            out[i, : len(house[key])] = house[key]
        batch[key] = out
    mask = np.zeros((len(households), length), dtype=bool)
    for i, house in enumerate(households):
        mask[i, : len(house["day"])] = True
    batch["mask"] = mask
    return batch


def iter_households(path: Path, order: Sequence[int] | None = None) -> Iterator[dict[str, Arr]]:
    """Stream one household (row group) at a time: RAM stays flat."""
    with pq.ParquetFile(path) as file:
        for group in order if order is not None else range(file.num_row_groups):
            table = file.read_row_group(group)
            yield {name: table.column(name).to_numpy(zero_copy_only=False) for name in table.column_names}


def iter_replay(
    path: Path,
    batch_households: int,
    episodes: int,
    seed: int | None = None,
) -> Iterator[Batch]:
    """Yield random ``[B, episodes]`` windows, one window per household, forever if seeded.

    Without a seed, make one ordered pass over non-overlapping windows.
    """
    with pq.ParquetFile(path) as file:
        n_groups = file.num_row_groups
    if seed is None:
        buffer: list[dict[str, Arr]] = []
        for house in iter_households(path):
            for start in range(0, len(house["day"]), episodes):
                buffer.append({k: v[start : start + episodes] for k, v in house.items()})
                if len(buffer) == batch_households:
                    yield pad_batch(buffer, episodes)
                    buffer = []
        if buffer:
            yield pad_batch(buffer, episodes)
        return
    rng = np.random.default_rng(seed)
    buffer = []  # carried across epochs, so fewer households than a batch still yields
    while True:
        order = rng.permutation(n_groups)
        for house in iter_households(path, order.tolist()):
            start = int(rng.integers(0, max(1, len(house["day"]) - episodes)))
            buffer.append({k: v[start : start + episodes] for k, v in house.items()})
            if len(buffer) == batch_households:
                yield pad_batch(buffer, episodes)
                buffer = []
