"""CoST parsing: 8x8 pressure captures resampled to [64 frames, 64 taxels] in 0-1."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from mofmind.core.paths import RAW, STORE

N_FRAMES = 64
N_TAXELS = 64
PRESSURE_MAX = 1023.0
GESTURE_NAMES = (
    "grab",
    "hit",
    "massage",
    "pat",
    "pinch",
    "poke",
    "press",
    "rub",
    "scratch",
    "slap",
    "squeeze",
    "stroke",
    "tap",
    "tickle",
)
VARIANT_NAMES = ("gentle", "normal", "rough")
EVENT_OF_GESTURE = {
    "stroke": "stroke_head",
    "rub": "stroke_head",
    "massage": "stroke_head",
    "squeeze": "hug",
    "grab": "hug",
    "press": "hug",
    "pat": "pat_tap",
    "tap": "pat_tap",
    "poke": "pat_tap",
    "tickle": "play",
    "scratch": "play",
    "hit": "rough_handling",
    "slap": "rough_handling",
    "pinch": "rough_handling",
}


def moflin_event(gesture: pd.Series, variant: pd.Series) -> pd.Series:
    """Map CoST labels to Moflin events; any rough variant is rough handling."""
    mapped = gesture.astype(str).map(EVENT_OF_GESTURE)
    return mapped.mask(variant.astype(str) == "rough", "rough_handling")


def resample_captures(
    values: npt.NDArray[np.float32], starts: npt.NDArray[np.int64], lengths: npt.NDArray[np.int64]
) -> npt.NDArray[np.float32]:
    """Linearly resample every capture to ``N_FRAMES`` without a Python loop."""
    pos = np.linspace(0.0, 1.0, N_FRAMES)[None, :] * (lengths - 1)[:, None]
    low = np.floor(pos).astype(np.int64)
    high = np.minimum(low + 1, lengths[:, None] - 1)
    weight = (pos - low).astype(np.float32)[..., None]
    lo = values[starts[:, None] + low]
    hi = values[starts[:, None] + high]
    return np.asarray(lo + (hi - lo) * weight, dtype=np.float32)


def subject_split(subjects: npt.NDArray[np.int64], seed: int = 50) -> dict[int, str]:
    """Split CoST participants roughly 2/3, 1/6, 1/6."""
    unique = np.unique(subjects)
    order = np.random.default_rng(seed).permutation(unique)
    n_eval = max(1, round(len(unique) / 6))
    names = ["test"] * n_eval + ["val"] * n_eval + ["train"] * (len(unique) - 2 * n_eval)
    return {int(s): name for s, name in zip(order, names, strict=True)}


def parse_cost(csv_path: Path) -> tuple[pd.DataFrame, npt.NDArray[np.float32]]:
    """Return one metadata row per capture and frames ``[N, 64, 64]``."""
    cols = ["subject", "variant", "gesture", "frame", *[f"ch{i}" for i in range(1, 65)]]
    raw = pd.read_csv(csv_path, header=0, names=cols, skipinitialspace=True, dtype=np.int16)
    is_start = (raw["frame"] == 1).to_numpy()
    starts = np.flatnonzero(is_start).astype(np.int64)
    lengths = np.diff(np.append(starts, len(raw))).astype(np.int64)
    values = raw[cols[4:]].to_numpy(dtype=np.float32) / PRESSURE_MAX
    frames = resample_captures(values, starts, lengths)

    meta = raw.iloc[starts][["subject", "variant", "gesture"]].reset_index(drop=True)
    total = frames.sum(axis=2)
    out = pd.DataFrame(
        {
            "touch_id": [f"T{i:05d}" for i in range(len(starts))],
            "subject_id": meta["subject"].astype("category"),
            "cost_gesture": pd.Categorical.from_codes(
                meta["gesture"].to_numpy(dtype=np.int64) - 1, pd.Index(GESTURE_NAMES)
            ),
            "variant": pd.Categorical.from_codes(
                meta["variant"].to_numpy(dtype=np.int64) - 1, pd.Index(VARIANT_NAMES)
            ),
        }
    )
    out["moflin_event"] = moflin_event(out["cost_gesture"], out["variant"]).astype("category")
    out["duration_s"] = (lengths / 135.0).astype(np.float32)  # CoST samples at 135 Hz
    out["peak_pressure"] = frames.max(axis=(1, 2))
    baseline = np.median(frames, axis=(1, 2), keepdims=True)
    out["contact_area_mean"] = ((frames > baseline + 0.05).mean(axis=(1, 2))).astype(np.float32)
    out["total_pressure"] = total.mean(axis=1).astype(np.float32)
    splits = subject_split(meta["subject"].to_numpy(dtype=np.int64))
    out["split"] = meta["subject"].map(splits).astype("category")
    return out, frames


def write_tactile_store(meta: pd.DataFrame, frames: npt.NDArray[np.float32], store: Path = STORE) -> Path:
    store.mkdir(parents=True, exist_ok=True)
    flat = pa.FixedSizeListArray.from_arrays(pa.array(frames.reshape(-1)), N_FRAMES * N_TAXELS)
    table = pa.Table.from_pandas(meta, preserve_index=False).append_column("frames", flat)
    path = store / "tactile_interaction_sequences.parquet"
    pq.write_table(table, path, row_group_size=1024)
    return path


def load_frames(store: Path = STORE) -> tuple[list[str], npt.NDArray[np.float32]]:
    table = pq.read_table(store / "tactile_interaction_sequences.parquet", columns=["touch_id", "frames"])
    column = table.column("frames").combine_chunks()
    frames = column.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
    return table.column("touch_id").to_pylist(), frames.reshape(-1, N_FRAMES, N_TAXELS)


def build(raw: Path = RAW, store: Path = STORE) -> pd.DataFrame:
    meta, frames = parse_cost(raw / "CoST.csv")
    write_tactile_store(meta, frames, store)
    return meta
