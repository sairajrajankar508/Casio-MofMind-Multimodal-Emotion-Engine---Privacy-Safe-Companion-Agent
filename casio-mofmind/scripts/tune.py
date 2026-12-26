"""Model selection for the two weakest heads, scored on VALIDATION speakers and subjects only."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from mofmind.core.paths import REPORTS, STORE, load_config
from mofmind.models import evaluate
from mofmind.models.dataset import Store
from mofmind.models.losses import online_triplet_loss
from mofmind.models.network import MofBrainNet
from mofmind.models.trainer import SpeakerSampler, cosine_adamw, seed_everything, train_touch

RESULTS: list[dict[str, Any]] = []


def record(row: dict[str, Any]) -> None:
    RESULTS.append(row)
    print(row, flush=True)
    (REPORTS / "tuning.json").write_text(json.dumps(RESULTS, indent=1), encoding="utf-8")


def tone(store: Store, name: str, steps: int, noise: float, wd: float, aux: float) -> None:
    seed_everything(50, 4)
    net = MofBrainNet()
    encoder = net.prosody
    encoder.fit_scaler(store.train_features())
    sampler = SpeakerSampler(store, 50)
    classes = len(sampler.groups)
    weights = nn.Parameter(torch.randn(classes, 64) * 0.1)
    opt, sched = cosine_adamw([*encoder.parameters(), weights], 1e-3, steps, wd)
    encoder.train()
    for _ in range(steps):
        chosen = sampler.rng.choice(classes, 32, replace=False)
        rows = torch.cat(
            [
                sampler.groups[c][torch.from_numpy(sampler.rng.integers(0, len(sampler.groups[c]), 6))]
                for c in chosen
            ]
        )
        x = store.prosody[rows]
        x = x + torch.randn_like(x) * noise * encoder.std
        labels = torch.arange(32).repeat_interleave(6)
        z = encoder(x)
        loss, _ = online_triplet_loss(z, labels, 0.3, 0.3)
        if aux:
            cosine: Tensor = z @ F.normalize(weights, dim=-1).T
            target = torch.from_numpy(chosen.astype(np.int64))[labels]
            margin = F.one_hot(target, classes) * 0.2
            loss = loss + aux * F.cross_entropy(20.0 * (cosine - margin), target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    encoder.eval()
    m = evaluate.speaker_metrics(net, store, "val")
    record(
        {
            "kind": "tone",
            "name": name,
            "steps": steps,
            "noise": noise,
            "wd": wd,
            "aux": aux,
            "val_eer": m["eer"],
            "val_min_dcf": m["min_dcf"],
        }
    )


def touch(store: Store, name: str, steps: int, variant: str, grid_shift: bool = False) -> None:
    seed_everything(50, 4)
    net = MofBrainNet(touch_encoder=variant)
    cfg = {**load_config("train")["touch_pretrain"], "grid_shift": grid_shift}
    started = time.time()
    train_touch(net, store, cfg, steps)
    net.eval()
    record(
        {
            "kind": "touch",
            "name": name,
            "steps": steps,
            "variant": variant,
            "val_macro_f1": evaluate.touch_metrics(net, store, "val")["macro_f1"],
            "seconds": round(time.time() - started),
        }
    )


def round_one(data: Store) -> None:
    tone(data, "triplet, 1500 steps (first run)", 1500, 0.02, 1e-2, 0.0)
    tone(data, "triplet, 500 steps", 500, 0.02, 1e-2, 0.0)
    tone(data, "triplet, noise 0.3, wd 0.1", 1500, 0.3, 0.1, 0.0)
    tone(data, "triplet + speaker cosine-softmax", 1500, 0.02, 1e-2, 0.5)
    tone(data, "triplet + cosine-softmax, noise 0.3", 1500, 0.3, 0.1, 0.5)
    tone(data, "triplet + cosine-softmax, 500 steps, noise 0.3", 500, 0.3, 0.1, 0.5)
    touch(data, "temporal conv (blueprint), 700 steps", 700, "temporal")
    touch(data, "temporal conv (blueprint), 2000 steps", 2000, "temporal")


def round_two(data: Store) -> None:
    tone(data, "cosine-softmax 0.5, 300 steps, noise 0.3", 300, 0.3, 0.1, 0.5)
    tone(data, "cosine-softmax 1.0, 500 steps, noise 0.3", 500, 0.3, 0.1, 1.0)
    tone(data, "cosine-softmax 0.5, 800 steps, noise 0.3", 800, 0.3, 0.1, 0.5)
    tone(data, "cosine-softmax 0.5, 500 steps, noise 0.6", 500, 0.6, 0.1, 0.5)
    touch(data, "spatial 2-D conv + temporal conv, 1200 steps", 1200, "spatial")
    touch(data, "temporal conv (blueprint), 6000 steps", 6000, "temporal")


if __name__ == "__main__":
    data = Store.load(STORE)
    previous = REPORTS / "tuning.json"
    if "3" in sys.argv[1:]:
        RESULTS.extend(json.loads(previous.read_text(encoding="utf-8")))
        touch(data, "spatial + temporal conv, grid-shift augmentation, 2500 steps", 2500, "spatial", True)
    elif "2" in sys.argv[1:]:
        RESULTS.extend(json.loads(previous.read_text(encoding="utf-8")))
        round_two(data)
    else:
        round_one(data)
        round_two(data)
