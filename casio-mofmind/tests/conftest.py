"""Synthetic miniature feature store so that tests run without the real datasets."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mofmind.core.paths import load_config
from mofmind.data import timeline
from mofmind.features.prosody import MFCC_COLUMNS
from mofmind.features.tactile import GESTURE_NAMES, VARIANT_NAMES, moflin_event, write_tactile_store

FEATURES = [f"eg{i}" for i in range(87)] + ["F0semitoneFrom27.5Hz_sma3nz_amean"] + MFCC_COLUMNS


def synthetic_prosody(speakers: int = 24, clips: int = 24, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ids = np.repeat([f"{1001 + i}" for i in range(speakers)], clips)
    split = {f"{1001 + i}": "train" if i < 14 else "val" if i < 19 else "test" for i in range(speakers)}
    identity = rng.normal(0, 1, (speakers, len(FEATURES)))
    x = np.repeat(identity, clips, axis=0) + rng.normal(0, 0.6, (len(ids), len(FEATURES)))
    meta = pd.DataFrame(
        {
            "clip_id": [f"c{i:05d}" for i in range(len(ids))],
            "speaker_id": pd.Categorical(ids),
            "emotion": pd.Categorical(np.tile(["ANG", "HAP", "NEU", "SAD"], len(ids) // 4)),
            "intensity": pd.Categorical(["XX"] * len(ids)),
            "sex": pd.Categorical(np.repeat(["Female", "Male"] * (speakers // 2), clips)),
            "age_band": pd.Categorical(np.repeat(["20s", "20s", "30s", "30s"] * (speakers // 4), clips)),
            "split": pd.Categorical([split[s] for s in ids]),
        }
    )
    return pd.concat([meta, pd.DataFrame(x.astype(np.float32), columns=FEATURES)], axis=1)


def synthetic_tactile(store: Path, subjects: int = 6, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    rows = [(s, g, v) for s in range(subjects) for g in range(14) for v in range(3)]
    meta = pd.DataFrame(
        {
            "touch_id": [f"T{i:05d}" for i in range(len(rows))],
            "subject_id": [s for s, _, _ in rows],
            "cost_gesture": pd.Categorical([GESTURE_NAMES[g] for _, g, _ in rows]),
            "variant": pd.Categorical([VARIANT_NAMES[v] for _, _, v in rows]),
        }
    )
    meta["moflin_event"] = moflin_event(meta["cost_gesture"], meta["variant"]).astype("category")
    meta["split"] = pd.Categorical(["train" if s < 4 else "val" if s == 4 else "test" for s, _, _ in rows])
    frames = np.stack([np.clip(rng.random((64, 64)) * 0.2 + 0.2 * v + 0.02 * g, 0, 1) for _, g, v in rows])
    write_tactile_store(meta, frames.astype(np.float32), store)


def small_rulebook(days: int = 6) -> dict[str, object]:
    cfg = copy.deepcopy(load_config("rulebook"))
    cfg["days"] = days
    cfg["households"] = {"train": 6, "val": 2, "test": 3}
    return cfg


@pytest.fixture(scope="session")
def mini_store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    store = tmp_path_factory.mktemp("store")
    synthetic_prosody().to_parquet(store / "owners_and_strangers_prosody.parquet", index=False)
    synthetic_tactile(store)
    timeline.build(store, small_rulebook())
    return store
