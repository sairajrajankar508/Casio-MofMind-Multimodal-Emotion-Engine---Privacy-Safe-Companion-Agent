"""EDA and evaluation figures plus Week 1 numbers."""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.manifold import TSNE

from mofmind.core.paths import FIGURES, MODELS, REPORTS, STORE
from mofmind.domain.snapshots import GESTURES, TRAITS
from mofmind.features import triplets
from mofmind.features.prosody import feature_columns
from mofmind.features.tactile import load_frames
from mofmind.models import evaluate
from mofmind.models.dataset import TOUCH_CLASSES, Store
from mofmind.models.trainer import load_checkpoint


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / f"{name}.png", dpi=110)
    plt.close()


def week1() -> dict[str, object]:
    tactile = pd.read_parquet(STORE / "tactile_interaction_sequences.parquet")
    _, frames = load_frames(STORE)
    fig, axes = plt.subplots(1, 5, figsize=(14, 3))
    for ax, name in zip(axes, TOUCH_CLASSES, strict=True):
        mean = frames[(tactile["moflin_event"] == name).to_numpy()].mean(axis=(0, 1)).reshape(8, 8)
        ax.imshow(mean[::-1], cmap="magma", vmin=0, vmax=0.4)
        ax.set_title(name)
        ax.axis("off")
    save("touch_pressure_maps")

    prosody = pd.read_parquet(STORE / "owners_and_strangers_prosody.parquet")
    columns = feature_columns(prosody)
    x = prosody[columns].to_numpy(np.float32)
    z = (x - x.mean(0)) / (x.std(0) + 1e-6)
    speakers = sorted(prosody["speaker_id"].astype(str).unique())[:8]
    pick = prosody["speaker_id"].astype(str).isin(speakers).to_numpy()
    xy = TSNE(2, random_state=50, init="pca").fit_transform(z[pick])
    plt.figure(figsize=(6, 5))
    plt.scatter(*xy.T, c=pd.factorize(prosody.loc[pick, "speaker_id"].astype(str))[0], cmap="tab10", s=8)
    plt.title("Raw tone features (t-SNE), 8 speakers")
    save("tone_tsne_raw")

    milestones = pd.read_parquet(STORE / "personality_milestones.parquet")
    households = pd.read_parquet(STORE / "households.parquet")
    styles = households["care_style"].unique()
    fig, axes = plt.subplots(1, len(styles), figsize=(16, 3), sharey=True)
    for ax, style in zip(axes, styles, strict=True):
        house = households.loc[households["care_style"] == style, "household_id"].iloc[0]
        rows = milestones[milestones["household_id"] == house]
        for trait in TRAITS:
            ax.plot(rows["day"], rows[f"p_{trait}"], label=trait)
        ax.set_title(style)
    axes[0].legend(fontsize=8)
    save("rulebook_personality_paths")

    table = pd.read_parquet(STORE / "triplets.parquet")
    train = prosody[prosody["split"] == "train"]
    raw = train[columns].to_numpy(np.float32)
    raw = (raw - raw.mean(0)) / (raw.std(0) + 1e-6)
    sample = table.sample(min(len(table), 50_000), random_state=50)
    shares = triplets.difficulty(sample, train["clip_id"].to_numpy(), raw)
    plt.figure(figsize=(4, 3))
    plt.bar(shares.index, shares.to_numpy())
    plt.title("Triplet difficulty (raw features)")
    save("triplet_difficulty")

    events = pd.read_parquet(STORE / "tactile_posture_events.parquet")
    as_object = events.astype({"event": object, "posture": object})
    return {
        "captures": len(tactile),
        "clips": len(prosody),
        "speakers": int(prosody["speaker_id"].nunique()),
        "events": len(events),
        "episodes": len(pd.read_parquet(STORE / "interaction_episodes.parquet")),
        "triplets": len(table),
        "same_sex_age_share": float(table["same_sex_age"].mean()),
        "difficulty": {k: float(v) for k, v in shares.items()},
        "events_mb_object": float(as_object.memory_usage(deep=True).sum() / 2**20),
        "events_mb_category": float(events.memory_usage(deep=True).sum() / 2**20),
        "splits": {
            k: int(v) for k, v in prosody.drop_duplicates("speaker_id")["split"].value_counts().items()
        },
    }


@torch.no_grad()
def week2() -> None:
    store = Store.load(STORE)
    net, _ = load_checkpoint(MODELS / "mofbrain.pt")
    rows = np.flatnonzero((store.clips["split"] == "test").to_numpy())
    z = net.prosody(store.prosody[torch.from_numpy(rows + 1)]).numpy()
    speakers = store.clips["speaker_id"].to_numpy()[rows]

    plt.figure(figsize=(5, 4))
    for raw, label in ((False, "MofBrain"), (True, "raw-feature cosine")):
        data = z
        if raw:
            x = store.prosody[torch.from_numpy(rows + 1)]
            data = torch.nn.functional.normalize((x - net.prosody.mean) / net.prosody.std, dim=-1).numpy()
        target, impostor, _ = evaluate.verification_scores(data, speakers)
        _, frr, far = evaluate.det_curve(target, impostor)
        plt.plot(far, frr, label=label)
    plt.plot([0, 1], [0, 1], "k:", lw=0.8)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlim(0.005, 1)
    plt.ylim(0.005, 1)
    plt.xlabel("false accept")
    plt.ylabel("false reject")
    plt.title("DET, unseen speakers")
    plt.legend()
    save("det_curve")

    owner = np.unique(speakers)[0]
    xy = TSNE(2, random_state=50, init="pca").fit_transform(z)
    plt.figure(figsize=(5, 4))
    plt.scatter(*xy[speakers != owner].T, s=6, c="#bbb", label="strangers")
    plt.scatter(*xy[speakers == owner].T, s=10, c="#c8643c", label="one owner")
    plt.legend()
    plt.title("Learned embeddings (t-SNE)")
    save("embedding_tsne")

    table = evaluate.rollout(net, store, "test")
    _, daily = evaluate.personality_metrics(table)
    first = table[table["household"] == 0].iloc[:200]
    plt.figure(figsize=(10, 3))
    plt.plot(first["v"].to_numpy(), label="valence")
    plt.plot(first["a"].to_numpy(), label="arousal")
    plt.legend()
    plt.title("Predicted VA, first 200 episodes of one test household")
    save("va_trace")

    # Tetrahedron corners give a 2-D view of the 4-trait simplex.
    corners = np.array([[0, 1], [0.95, -0.3], [-0.95, -0.3], [0, 0]])
    plt.figure(figsize=(5, 5))
    for _, rows_ in daily.groupby("household"):
        path = rows_[["p0", "p1", "p2", "p3"]].to_numpy() @ corners
        plt.plot(*path.T, lw=0.8)
        plt.plot(*path[-1], "o", ms=3, c="k")
    for point, name in zip(corners, TRAITS, strict=True):
        plt.annotate(name, point)
    plt.title("50-day personality paths, test households")
    plt.axis("equal")
    save("personality_simplex")

    plt.figure(figsize=(5, 3))
    plt.hist(daily["kl"], bins=50)
    plt.axvline(0.02, c="r", lw=1)
    plt.title("Daily personality KL (budget 0.02)")
    save("daily_kl_hist")

    batch = next(store.batches("test", 4, 256, store.centroids(net)))
    taus = np.linspace(0.3, 2.0, 18)
    entropy = []
    for tau in taus:
        out = net(
            batch["frames"],
            batch["context"],
            batch["prosody"],
            batch["centroid"],
            batch["pi_prev"],
            batch["day"],
            float(tau),
        )
        logp = torch.log_softmax(out.logits[batch["mask"]], -1)
        entropy.append(float(-(logp.exp() * logp).sum(-1).mean()))
    plt.figure(figsize=(5, 3))
    plt.plot(taus, entropy)
    plt.axhline(np.log(len(GESTURES)), ls=":", c="k")
    plt.xlabel("temperature")
    plt.ylabel("entropy (nats)")
    save("entropy_vs_tau")


if __name__ == "__main__":
    FIGURES.mkdir(parents=True, exist_ok=True)
    start = time.time()
    (REPORTS / "week1.json").write_text(json.dumps(week1(), indent=1), encoding="utf-8")
    if (MODELS / "mofbrain.pt").exists():
        week2()
    print(f"figures done in {time.time() - start:.0f}s")
