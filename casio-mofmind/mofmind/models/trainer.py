"""Three-phase training: tone encoder, touch encoder, joint multi-task."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mofmind.core.decorators import atomic_checkpoint
from mofmind.core.paths import load_config
from mofmind.models.affective_core import CoreConfig
from mofmind.models.dataset import Store
from mofmind.models.losses import has_collapsed, kl_budget, online_triplet_loss, reward_weighted_ce
from mofmind.models.network import MofBrainNet

EPISODES_PER_DAY = 18


@dataclass(slots=True)
class Experiment:
    name: str = "full"
    core: CoreConfig = field(default_factory=CoreConfig)
    policy_mlp: bool = False
    overrides: dict[str, Any] = field(default_factory=dict)  # multitask config keys
    touch_pretrain: bool = True


@atomic_checkpoint
def save_checkpoint(path: Any, net: MofBrainNet, meta: dict[str, Any]) -> None:
    torch.save({"model": net.state_dict(), "meta": meta}, path)


def load_checkpoint(path: Path) -> tuple[MofBrainNet, dict[str, Any]]:
    blob = torch.load(path, weights_only=True)
    meta = blob["meta"]
    net = MofBrainNet(CoreConfig(**meta.get("core", {})), meta.get("policy_mlp", False))
    net.load_state_dict(blob["model"])
    net.eval()
    return net, meta


def seed_everything(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)


def cosine_adamw(params: Any, lr: float, steps: int, weight_decay: float = 1e-2) -> tuple[Any, Any]:
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 30) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps))
    )
    return opt, sched


class SpeakerSampler:
    """Batches of ``speakers x clips`` mixing emotions, from training speakers only."""

    def __init__(self, store: Store, seed: int) -> None:
        train = store.clips[store.clips["split"] == "train"]
        self.groups = [
            torch.from_numpy(np.asarray(g.index, dtype=np.int64) + 1) for _, g in train.groupby("speaker_id")
        ]
        self.rng = np.random.default_rng(seed)
        self.features = store.prosody

    def sample(self, speakers: int, clips: int, noise: float = 0.02) -> tuple[Tensor, Tensor, Tensor]:
        chosen = self.rng.choice(len(self.groups), size=min(speakers, len(self.groups)), replace=False)
        rows = torch.cat(
            [
                self.groups[c][torch.from_numpy(self.rng.integers(0, len(self.groups[c]), clips))]
                for c in chosen
            ]
        )
        labels = torch.arange(len(chosen)).repeat_interleave(clips)
        x = self.features[rows]
        identity = torch.from_numpy(np.asarray(chosen, dtype=np.int64))[labels]
        return x + torch.randn_like(x) * noise * x.std(0), labels, identity


def train_prosody(
    net: MofBrainNet, store: Store, cfg: dict[str, Any], seed: int, steps: int | None = None
) -> list[dict[str, float]]:
    steps = steps or cfg["steps"]
    net.prosody.fit_scaler(store.train_features())
    sampler = SpeakerSampler(store, seed)
    aux_weight = float(cfg.get("aux_weight", 0.0))
    noise = float(cfg.get("noise", 0.02))
    # Class prototypes exist only during training; verification still uses cosine to enrolment.
    prototypes = nn.Parameter(torch.randn(len(sampler.groups), 64) * 0.1)
    params = [*net.prosody.parameters(), prototypes]
    opt, sched = cosine_adamw(params, cfg["lr"], steps, cfg["weight_decay"])
    history = []
    net.prosody.train()
    for step in range(steps):
        x, labels, identity = sampler.sample(cfg["speakers_per_batch"], cfg["clips_per_speaker"], noise)
        z = net.prosody(x)
        loss, stats = online_triplet_loss(z, labels, cfg["margin"], cfg["hard_cap"])
        if aux_weight:
            cosine = z @ F.normalize(prototypes, dim=-1).T
            margin = F.one_hot(identity, len(sampler.groups)) * 0.2
            loss = loss + aux_weight * F.cross_entropy(20.0 * (cosine - margin), identity)
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps - 1:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    **stats,
                    "collapsed": float(has_collapsed(z.detach())),
                }
            )
    net.prosody.eval()
    return history


def augment_touch(frames: Tensor, grid_shift: bool = False) -> Tensor:
    """Random circular time shift, taxel noise, pressure gain and (optionally) hand position."""
    if grid_shift:
        dy, dx = (int(v) for v in torch.randint(-1, 2, (2,)))
        frames = frames.reshape(*frames.shape[:-1], 8, 8).roll((dy, dx), dims=(-2, -1)).flatten(-2)
    shift = int(torch.randint(-6, 7, (1,)))
    gain = 0.85 + 0.3 * torch.rand(len(frames), 1, 1)
    return (frames.roll(shift, dims=1) * gain + torch.randn_like(frames) * 0.01).clamp(0, 1)


def train_touch(net: MofBrainNet, store: Store, cfg: dict[str, Any], steps: int | None = None) -> None:
    steps = steps or cfg["steps"]
    rows = torch.from_numpy(np.flatnonzero(store.touch_split == "train") + 1)
    labels = torch.from_numpy(store.touch_label.astype(np.int64))
    weight = torch.bincount(labels[rows - 1], minlength=5).float()
    weight = (weight.sum() / (5 * weight.clamp_min(1))).sqrt()
    opt, sched = cosine_adamw(net.core.touch.parameters(), cfg["lr"], steps)
    net.train()
    for _ in range(steps):
        pick = rows[torch.randint(0, len(rows), (cfg["batch"],))]
        frames = augment_touch(store.frames[pick].float(), cfg.get("grid_shift", False))
        logits = net.core.touch.classify(net.core.touch(frames))
        loss = F.cross_entropy(logits, labels[pick - 1], weight=weight)
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        opt.step()
        sched.step()


def multitask_loss(
    net: MofBrainNet, data: dict[str, Tensor], cfg: dict[str, Any]
) -> tuple[Tensor, dict[str, float]]:
    out = net(
        data["frames"], data["context"], data["prosody"], data["centroid"], data["pi_prev"], data["day"]
    )
    mask = data["mask"]
    va = F.huber_loss(out.va[mask], data["va"][mask], delta=0.2)
    policy = reward_weighted_ce(out.logits[mask], data["gesture"][mask], data["reward"][mask], cfg["eta"])
    pi = F.mse_loss(out.pi[mask], data["pi"][mask])
    lag = min(EPISODES_PER_DAY, out.pi.shape[1] - 1)
    budget = kl_budget(out.pi[:, lag:][mask[:, lag:]], out.pi[:, :-lag][mask[:, lag:]], cfg["kappa"])
    labelled = mask & (data["touch_label"] >= 0)
    touch = F.cross_entropy(out.touch_logits[labelled], data["touch_label"][labelled])
    total = (
        cfg["lambda_va"] * va
        + cfg["lambda_pol"] * policy
        + cfg["lambda_pi"] * pi
        + cfg["beta"] * budget
        + 0.3 * touch
    )
    return total, {
        "va": float(va.detach()),
        "policy": float(policy.detach()),
        "pi": float(pi.detach()),
        "touch": float(touch.detach()),
    }


def train_multitask(
    net: MofBrainNet,
    store: Store,
    cfg: dict[str, Any],
    prosody_cfg: dict[str, Any],
    seed: int,
    steps: int | None = None,
) -> list[dict[str, float]]:
    steps = steps or cfg["steps"]
    centroids = store.centroids(net)
    batches = store.batches("train", cfg["households_per_batch"], cfg["episodes"], centroids, seed=seed)
    sampler = SpeakerSampler(store, seed + 1)
    # The tone encoder keeps learning slowly from the triplet term only.
    main = [p for n, p in net.named_parameters() if not n.startswith("prosody.")]
    opt, sched = cosine_adamw(main, cfg["lr"], steps)
    tone_opt = torch.optim.AdamW(net.prosody.parameters(), lr=2e-5, weight_decay=1e-2)
    history: list[dict[str, float]] = []
    net.train()
    net.prosody.eval()
    for step in range(steps):
        data = next(batches)
        loss, stats = multitask_loss(net, data, cfg)
        if cfg["lambda_trip"] > 0 and step % 5 == 0:
            x, labels, _ = sampler.sample(prosody_cfg["speakers_per_batch"], 4)
            triplet, _ = online_triplet_loss(
                net.prosody(x), labels, prosody_cfg["margin"], prosody_cfg["hard_cap"]
            )
            tone_opt.zero_grad()
            (cfg["lambda_trip"] * triplet).backward()  # type: ignore[no-untyped-call]
            tone_opt.step()
        opt.zero_grad()
        loss.backward()  # type: ignore[no-untyped-call]
        nn.utils.clip_grad_norm_(main, cfg["grad_clip"])
        opt.step()
        sched.step()
        if step % 25 == 0 or step == steps - 1:
            history.append({"step": step, "total": float(loss.detach()), **stats})
            print(
                f"  step {step:4d} total={float(loss.detach()):.3f} "
                + " ".join(f"{k}={v:.3f}" for k, v in stats.items()),
                flush=True,
            )
    net.eval()
    return history


def fit(
    store: Store,
    out_dir: Path,
    experiment: Experiment | None = None,
    scale: float = 1.0,
    prosody_from: Path | None = None,
    touch_from: Path | None = None,
) -> MofBrainNet:
    """Train one experiment and checkpoint it atomically. ``scale`` shrinks all step counts."""
    experiment = experiment or Experiment()
    cfg = load_config("train")
    seed_everything(cfg["seed"], cfg["threads"])
    started = time.time()
    net = MofBrainNet(experiment.core, experiment.policy_mlp)
    multi = {**cfg["multitask"], **experiment.overrides}

    def scaled(n: int) -> int:
        return max(2, round(n * scale))

    history: dict[str, Any] = {}
    if prosody_from is None:
        history["prosody"] = train_prosody(
            net, store, cfg["prosody"], cfg["seed"], scaled(cfg["prosody"]["steps"])
        )
    else:
        net.prosody.load_state_dict(load_checkpoint(prosody_from)[0].prosody.state_dict())
        net.prosody.eval()
    if touch_from is not None:
        net.core.touch.load_state_dict(load_checkpoint(touch_from)[0].core.touch.state_dict())
    elif experiment.touch_pretrain:
        train_touch(net, store, cfg["touch_pretrain"], scaled(cfg["touch_pretrain"]["steps"]))
    history["multitask"] = train_multitask(
        net, store, multi, cfg["prosody"], cfg["seed"], scaled(multi["steps"])
    )
    meta = {"core": asdict(experiment.core), "policy_mlp": experiment.policy_mlp, "name": experiment.name}
    out_dir.mkdir(parents=True, exist_ok=True)
    save_checkpoint(out_dir / "mofbrain.pt", net, meta)
    history["seconds"] = round(time.time() - started, 1)
    (out_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    return net
