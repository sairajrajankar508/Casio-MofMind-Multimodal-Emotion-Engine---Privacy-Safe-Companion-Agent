"""All Section 2.2 KPIs, measured on unseen speakers, subjects and households."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch
from torch.nn import functional as F

from mofmind.domain.snapshots import AFFECTIONATE_GESTURES, GESTURES
from mofmind.models.dataset import TOUCH_CLASSES, Store
from mofmind.models.losses import kl_divergence, mean_pairwise_cosine
from mofmind.models.network import MofBrainNet

Arr = npt.NDArray[Any]
N_ENROL = 10


def det_curve(target: Arr, impostor: Arr) -> tuple[Arr, Arr, Arr]:
    """Thresholds with false-reject and false-accept rates."""
    scores = np.concatenate([target, impostor])
    labels = np.concatenate([np.ones(len(target)), np.zeros(len(impostor))])
    order = np.argsort(scores, kind="stable")
    labels, scores = labels[order], scores[order]
    frr = np.concatenate([[0.0], np.cumsum(labels) / len(target)])
    far = np.concatenate([[1.0], 1.0 - np.cumsum(1 - labels) / len(impostor)])
    return np.concatenate([[scores[0] - 1e-6], scores]), frr, far


def eer_and_dcf(target: Arr, impostor: Arr, p_target: float = 0.05) -> tuple[float, float]:
    _, frr, far = det_curve(target, impostor)
    i = int(np.argmin(np.abs(frr - far)))
    dcf = p_target * frr + (1 - p_target) * far
    return float((frr[i] + far[i]) / 2), float(dcf.min() / min(p_target, 1 - p_target))


def verification_scores(z: Arr, speakers: Arr) -> tuple[Arr, Arr, Arr]:
    """Enrol each speaker with their first 10 clips, score every other clip against every centroid."""
    names = np.unique(speakers)
    enrol = np.zeros(len(z), bool)
    for name in names:
        enrol[np.flatnonzero(speakers == name)[:N_ENROL]] = True
    centroids = np.stack([z[enrol & (speakers == n)].mean(0) for n in names])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-8
    scores = z[~enrol] @ centroids.T
    is_target = speakers[~enrol][:, None] == names[None, :]
    return scores[is_target], scores[~is_target], ~enrol


@torch.no_grad()
def speaker_metrics(
    net: MofBrainNet, store: Store, split: str = "test", raw_baseline: bool = False
) -> dict[str, float]:
    rows = np.flatnonzero((store.clips["split"] == split).to_numpy())
    x = store.prosody[torch.from_numpy(rows + 1)]
    if raw_baseline:
        z = F.normalize((x - net.prosody.mean) / net.prosody.std, dim=-1)
    else:
        z = net.prosody(x)
    speakers = store.clips["speaker_id"].to_numpy()[rows]
    target, impostor, scored = verification_scores(z.numpy(), speakers)
    eer, dcf = eer_and_dcf(target, impostor)
    out = {"eer": eer, "min_dcf": dcf, "mean_cosine": float(mean_pairwise_cosine(z))}
    emotions = store.clips["emotion"].to_numpy()[rows][scored]
    names = np.unique(speakers)
    own = speakers[scored][:, None] == names[None, :]
    all_scores = (
        z.numpy()[scored]
        @ np.stack(
            [
                F.normalize(
                    z[torch.from_numpy(np.flatnonzero(speakers == n)[:N_ENROL])].mean(0), dim=0
                ).numpy()
                for n in names
            ]
        ).T
    )
    for emotion in np.unique(emotions):
        m = emotions == emotion
        out[f"eer_{emotion}"] = eer_and_dcf(all_scores[m][own[m]], all_scores[m][~own[m]])[0]
    return out


@torch.no_grad()
def touch_metrics(net: MofBrainNet, store: Store, split: str = "test") -> dict[str, Any]:
    from sklearn.metrics import confusion_matrix, f1_score

    rows = torch.from_numpy(np.flatnonzero(store.touch_split == split) + 1)
    preds = []
    for chunk in torch.split(rows, 256):
        preds.append(net.core.touch.classify(net.core.touch(store.frames[chunk].float())).argmax(1))
    pred = torch.cat(preds).numpy()
    true = store.touch_label[(rows - 1).numpy()]
    return {
        "macro_f1": float(f1_score(true, pred, average="macro")),
        "confusion": confusion_matrix(true, pred, labels=range(5)).tolist(),
        "classes": list(TOUCH_CLASSES),
    }


def _js(p: Arr, q: Arr) -> Arr:
    p, q = np.clip(p, 1e-6, 1), np.clip(q, 1e-6, 1)
    m = (p + q) / 2
    return np.asarray(0.5 * (p * np.log(p / m)).sum(-1) + 0.5 * (q * np.log(q / m)).sum(-1))


def mean_pairwise_js(dists: Arr) -> float:
    i, j = np.triu_indices(len(dists), 1)
    return float(_js(dists[i], dists[j]).mean())


@torch.no_grad()
def rollout(net: MofBrainNet, store: Store, split: str = "test", stranger_swap: bool = False) -> pd.DataFrame:
    """Full 50-day sequential pass for every household of a split (own predictions fed back)."""
    centroids = store.centroids(net)
    frames: list[pd.DataFrame] = []
    test_clips = np.flatnonzero((store.clips["split"] == split).to_numpy()) + 1
    rng = np.random.default_rng(50)
    for data in store.batches(split, 1, 4096, centroids):
        n = int(data["mask"].sum())
        d = {k: v[:, :n] if v.ndim > 1 and k not in ("centroid", "pi_prev") else v for k, v in data.items()}
        pi_prev = torch.full((1, 4), 0.25)
        prosody = d["prosody"]
        voiced = prosody[0].abs().sum(-1) > 0
        if stranger_swap:
            # Counterfactual: the same episodes, spoken by someone outside the household.
            owner = d["centroid"][0]
            z = net.prosody(store.prosody[torch.from_numpy(test_clips)])
            strangers = test_clips[((z @ owner) < float((z @ owner).quantile(0.5))).numpy()]
            prosody = prosody.clone()
            prosody[0, voiced] = store.prosody[torch.from_numpy(rng.choice(strangers, int(voiced.sum())))]
        out = net(d["frames"], d["context"], prosody, d["centroid"], pi_prev, d["day"])
        probs = torch.softmax(out.logits[0], -1)
        affection = probs[:, [GESTURES.index(g) for g in AFFECTIONATE_GESTURES]].sum(-1)
        table = pd.DataFrame(
            {
                "household": len(frames),
                "day": d["day"][0].numpy().astype(int),
                "va_err_v": (out.va[0, :, 0] - d["va"][0, :, 0]).abs().numpy(),
                "va_err_a": (out.va[0, :, 1] - d["va"][0, :, 1]).abs().numpy(),
                "v": out.va[0, :, 0].numpy(),
                "a": out.va[0, :, 1].numpy(),
                "ce": F.cross_entropy(out.logits[0], d["gesture"][0], reduction="none").numpy(),
                "entropy": (-(probs * probs.clamp_min(1e-9).log()).sum(-1)).numpy(),
                "affection": affection.numpy(),
                "voiced": voiced.numpy(),
                "familiarity": out.familiarity[0].numpy(),
                "p0": out.pi[0, :, 0].numpy(),
                "p1": out.pi[0, :, 1].numpy(),
                "p2": out.pi[0, :, 2].numpy(),
                "p3": out.pi[0, :, 3].numpy(),
            }
        )
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def personality_metrics(table: pd.DataFrame) -> tuple[dict[str, float], pd.DataFrame]:
    daily = table.groupby(["household", "day"])[["p0", "p1", "p2", "p3"]].last().reset_index()
    persona = daily[["p0", "p1", "p2", "p3"]].to_numpy()
    previous = daily.groupby("household")[["p0", "p1", "p2", "p3"]].shift(1).fillna(0.25).to_numpy()
    daily["kl"] = kl_divergence(torch.from_numpy(persona), torch.from_numpy(previous)).numpy()
    last = daily[daily["day"] == daily["day"].max()]
    return (
        {
            "daily_kl_mean": float(daily["kl"].mean()),
            "daily_kl_max": float(daily["kl"].max()),
            "js_day50": mean_pairwise_js(last[["p0", "p1", "p2", "p3"]].to_numpy()),
        },
        daily,
    )


def evaluate(net: MofBrainNet, store: Store, split: str = "test") -> dict[str, Any]:
    net.eval()
    table = rollout(net, store, split)
    persona, daily = personality_metrics(table)
    other = rollout(net, store, split, stranger_swap=True)
    voiced = table["voiced"]
    keys = [table["household"], table["day"]]
    own_aff = table["affection"].where(voiced).groupby(keys).mean()
    other_aff = other["affection"].where(voiced).groupby(keys).mean()
    days = daily.set_index(["household", "day"])
    rulebook = store.batches(split, 1, 4096, store.centroids(net))
    truth = [d["pi"][0][d["mask"][0]] for d in rulebook]
    day_index = [g["day"] for _, g in table.groupby("household")]
    truth_day50 = np.stack(
        [
            t[torch.from_numpy((d == d.max()).to_numpy())][-1].numpy()
            for t, d in zip(truth, day_index, strict=True)
        ]
    )
    return {
        "speaker": speaker_metrics(net, store, split),
        "speaker_raw_baseline": speaker_metrics(net, store, split, raw_baseline=True),
        "touch": touch_metrics(net, store, split),
        "va_mae": float(table[["va_err_v", "va_err_a"]].to_numpy().mean()),
        "policy_ce": float(table["ce"].mean()),
        "policy_entropy_mean_daily_min": float(table.groupby(keys)["entropy"].mean().min()),
        "personality": persona,
        "rulebook_js_day50": mean_pairwise_js(truth_day50),
        "bond": {
            "days_owner_more_affectionate": float((own_aff > other_aff).mean()),
            "days_kl_in_budget": float((days["kl"] <= 0.02).mean()),
            "per_day": pd.DataFrame({"affection_ok": own_aff > other_aff, "kl_ok": days["kl"] <= 0.02})
            .reset_index()
            .to_dict(orient="list"),
        },
    }
