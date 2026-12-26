"""Non-verbal tone features: 88 eGeMAPS functionals + 40 MFCC statistics = 128-D.

Each clip is read once. Only speaker ID, emotion label and the vector are kept: no
audio, no sentence code, no text. There is no speech recognition anywhere.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from mofmind.core.paths import RAW, STORE

N_EGEMAPS = 88
N_MFCC = 20
DIM = N_EGEMAPS + 2 * N_MFCC
EMOTIONS = ("ANG", "DIS", "FEA", "HAP", "NEU", "SAD")
MFCC_COLUMNS = [f"mfcc_{stat}_{i}" for stat in ("mean", "std") for i in range(1, N_MFCC + 1)]

_smile: Any = None


def clip_id(file_name: str) -> str:
    """Opaque ID: the file name (which holds a sentence code) is never stored."""
    return hashlib.sha256(file_name.encode()).hexdigest()[:16]


def mfcc_stats(signal: npt.NDArray[np.float32], sr: int) -> npt.NDArray[np.float32]:
    """Mean and std of 20 MFCCs; the frame sequence is discarded."""
    import librosa

    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]).astype(np.float32)


def extract_clip(path: Path) -> tuple[list[str], npt.NDArray[np.float32]] | None:
    """Feature names and the 128-D vector of one clip, or ``None`` if unreadable."""
    global _smile
    import opensmile
    import soundfile as sf

    if _smile is None:
        _smile = opensmile.Smile(
            feature_set=opensmile.FeatureSet.eGeMAPSv02,
            feature_level=opensmile.FeatureLevel.Functionals,
        )
    try:
        signal, sr = sf.read(path, dtype="float32")
    except (sf.LibsndfileError, OSError):
        return None
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    functionals = _smile.process_signal(signal, sr)
    vector = np.concatenate([functionals.to_numpy(np.float32)[0], mfcc_stats(signal, sr)])
    return list(functionals.columns), np.nan_to_num(vector).astype(np.float32)


def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, [0, 29, 39, 49, 59, 200], labels=["20s", "30s", "40s", "50s", "60+"])


def speaker_split(speakers: list[str], seed: int = 50) -> dict[str, str]:
    """61 train / 15 validation / 15 test speakers, disjoint."""
    order = np.random.default_rng(seed).permutation(sorted(speakers))
    n_eval = round(len(order) * 15 / 91)
    names = ["test"] * n_eval + ["val"] * n_eval + ["train"] * (len(order) - 2 * n_eval)
    return {str(s): name for s, name in zip(order, names, strict=True)}


def build_table(paths: list[Path], demographics: pd.DataFrame, workers: int = 4) -> pd.DataFrame:
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(extract_clip, paths, chunksize=32))
    else:
        results = [extract_clip(p) for p in paths]
    kept = [(p, r) for p, r in zip(paths, results, strict=True) if r is not None]
    names = kept[0][1][0]
    features = pd.DataFrame(np.stack([r[1] for _, r in kept]), columns=names + MFCC_COLUMNS)

    parts = pd.Series([p.stem for p, _ in kept]).str.split("_", expand=True)  # speaker_SENT_EMO_LEVEL
    meta = pd.DataFrame(
        {
            "clip_id": [clip_id(p.name) for p, _ in kept],
            "speaker_id": parts[0],
            "emotion": parts[2].astype("category"),
            "intensity": parts[3].astype("category"),
        }
    )
    demo = demographics.assign(speaker_id=demographics["ActorID"].astype(str))
    meta = meta.merge(demo[["speaker_id", "Age", "Sex"]], on="speaker_id", how="left")
    meta["sex"] = meta.pop("Sex").astype("category")
    meta["age_band"] = age_band(meta.pop("Age"))
    meta["split"] = (
        meta["speaker_id"].map(speaker_split(sorted(meta["speaker_id"].unique()))).astype("category")
    )
    meta["speaker_id"] = meta["speaker_id"].astype("category")
    return pd.concat([meta, features], axis=1)


def feature_columns(table: pd.DataFrame) -> list[str]:
    """The 128 numeric feature columns, in storage order."""
    meta = {
        "clip_id",
        "speaker_id",
        "emotion",
        "intensity",
        "sex",
        "age_band",
        "split",
        "household_id",
        "role",
    }
    return [c for c in table.columns if c not in meta]


def build(raw: Path = RAW, store: Path = STORE, workers: int = 4, limit: int | None = None) -> pd.DataFrame:
    paths = sorted((raw / "AudioWAV").glob("*.wav"))[:limit]
    table = build_table(paths, pd.read_csv(raw / "VideoDemographics.csv"), workers)
    store.mkdir(parents=True, exist_ok=True)
    table.to_parquet(store / "owners_and_strangers_prosody.parquet", index=False)
    return table
