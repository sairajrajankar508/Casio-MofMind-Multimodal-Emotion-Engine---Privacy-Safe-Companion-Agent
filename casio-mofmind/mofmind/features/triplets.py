"""Offline (anchor, positive, negative) table with hard negatives, fully vectorised."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

from mofmind.core.paths import STORE


def _pick_rows(
    rng: np.random.Generator,
    group_of_query: npt.NDArray[np.int64],
    group_of_pool: npt.NDArray[np.int64],
    k: int,
) -> npt.NDArray[np.int64]:
    """For every query draw ``k`` random pool rows from its group (with replacement)."""
    order = np.argsort(group_of_pool, kind="stable")
    n_groups = int(max(group_of_pool.max(), group_of_query.max())) + 1
    counts = np.bincount(group_of_pool, minlength=n_groups)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    size = counts[group_of_query][:, None]
    offset = (rng.random((len(group_of_query), k)) * size).astype(np.int64)
    return np.asarray(order[starts[group_of_query][:, None] + offset], dtype=np.int64)


def mine_triplets(
    prosody: pd.DataFrame,
    positives: int = 8,
    negatives: int = 6,
    hard_share: float = 0.7,
    seed: int = 50,
) -> pd.DataFrame:
    """Cross-emotion positives per speaker; hard negatives by sex x age band x pitch quartile."""
    rng = np.random.default_rng(seed)
    df = prosody.reset_index(drop=True)
    pitch_col = (
        "F0semitoneFrom27.5Hz_sma3nz_amean" if "F0semitoneFrom27.5Hz_sma3nz_amean" in df else "f0_mean"
    )
    mean_pitch = df.groupby("speaker_id", observed=True)[pitch_col].transform("mean")
    speaker = pd.factorize(df["speaker_id"])[0].astype(np.int64)
    demo = df.groupby(["sex", "age_band"], observed=True, sort=False).ngroup().to_numpy()
    quartile = (
        mean_pitch.groupby(demo).rank(pct=True).mul(4).apply(np.ceil).clip(1, 4).astype(int) - 1
    ).to_numpy()
    hard_group = pd.factorize(demo * 4 + quartile)[0].astype(np.int64)

    # Over-draw candidates, then keep those that satisfy the constraint.
    pos = _pick_rows(rng, speaker, speaker, positives * 4)
    emotion = pd.factorize(df["emotion"])[0]
    pos_ok = emotion[pos] != emotion[:, None]
    pos_order = np.argsort(~pos_ok, axis=1, kind="stable")[:, :positives]
    pos = np.take_along_axis(pos, pos_order, axis=1)

    n_hard = round(negatives * hard_share)
    hard = _pick_rows(rng, hard_group, hard_group, n_hard * 6)
    same_demo = _pick_rows(rng, demo.astype(np.int64), demo.astype(np.int64), n_hard * 6)
    easy = _pick_rows(rng, np.zeros(len(df), np.int64), np.zeros(len(df), np.int64), (negatives - n_hard) * 4)

    def keep(cands: npt.NDArray[np.int64], k: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        ok = speaker[cands] != speaker[:, None]
        order = np.argsort(~ok, axis=1, kind="stable")[:, :k]
        return np.take_along_axis(cands, order, axis=1), np.take_along_axis(ok, order, axis=1)

    hard_pick, hard_ok = keep(hard, n_hard)
    # A pitch bucket holding a single speaker has no other-speaker candidate: fall back to sex x age band.
    demo_pick, demo_ok = keep(same_demo, n_hard)
    hard_pick = np.where(hard_ok, hard_pick, demo_pick)
    hard_ok = hard_ok | demo_ok
    easy_pick, easy_ok = keep(easy, negatives - n_hard)
    neg = np.concatenate([hard_pick, easy_pick], axis=1)
    neg_ok = np.concatenate([hard_ok, easy_ok], axis=1)

    n = len(df)
    a_idx = np.repeat(np.arange(n), positives * negatives)
    p_idx = np.repeat(pos, negatives, axis=1).ravel()
    n_idx = np.tile(neg, (1, positives)).ravel()
    valid = (emotion[p_idx] != emotion[a_idx]) & np.tile(neg_ok, (1, positives)).ravel()

    ids = df["clip_id"].to_numpy()
    a_idx, p_idx, n_idx = a_idx[valid], p_idx[valid], n_idx[valid]
    return pd.DataFrame(
        {
            "anchor_clip": pd.Categorical(ids[a_idx]),
            "positive_clip": pd.Categorical(ids[p_idx]),
            "negative_clip": pd.Categorical(ids[n_idx]),
            "same_sex_age": demo[a_idx] == demo[n_idx],
            "same_pitch_bucket": hard_group[a_idx] == hard_group[n_idx],
        }
    )


def difficulty(
    triplets: pd.DataFrame,
    clip_ids: npt.NDArray[np.object_],
    embeddings: npt.NDArray[np.float32],
    margin: float = 0.3,
) -> pd.Series:
    """Share of easy / semi-hard / hard triplets under a given embedding."""
    index = pd.Index(clip_ids)
    z = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
    a, p, n = (
        z[index.get_indexer(pd.Index(triplets[c].astype(str)))]
        for c in ("anchor_clip", "positive_clip", "negative_clip")
    )
    dap = np.linalg.norm(a - p, axis=1)
    dan = np.linalg.norm(a - n, axis=1)
    label = np.select([dan < dap, dan < dap + margin], ["hard", "semi_hard"], "easy")
    return pd.Series(label).value_counts(normalize=True)


def build(store: Path = STORE) -> pd.DataFrame:
    prosody = pd.read_parquet(store / "owners_and_strangers_prosody.parquet")
    table = mine_triplets(prosody[prosody["split"] == "train"])
    table.to_parquet(store / "triplets.parquet", index=False)
    return table
