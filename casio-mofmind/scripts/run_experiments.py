"""Experiment table: 4 tone-encoder runs and 11 multi-task ablations, scored on VALIDATION data."""

from __future__ import annotations

import json
import sys
import time
from typing import Any

from mofmind.core.paths import MODELS, REPORTS, STORE, load_config
from mofmind.models import evaluate
from mofmind.models.affective_core import CoreConfig
from mofmind.models.dataset import Store
from mofmind.models.network import MofBrainNet
from mofmind.models.trainer import Experiment, fit, seed_everything, train_prosody

PROSODY_RUNS = {
    "tone: selected config": {},
    "tone: margin 0.5": {"margin": 0.5},
    "tone: no hard cap (100%)": {"hard_cap": 0.999},
    "tone: triplet only (no cosine-softmax)": {"aux_weight": 0.0},
}
ABLATIONS = [
    Experiment("baseline"),
    Experiment("concat (no cross-attention)", CoreConfig(cross_attention=False)),
    Experiment("no familiarity input", CoreConfig(use_familiarity=False)),
    Experiment("no KL budget", overrides={"beta": 0.0}),
    Experiment("Transformer instead of GRU", CoreConfig(temporal="transformer")),
    Experiment("policy MLP head", policy_mlp=True),
    Experiment("no reward weighting", overrides={"eta": 1e9}),
    Experiment("no personality supervision", overrides={"lambda_pi": 0.0}),
    Experiment(
        "temporal conv only (blueprint encoder)", CoreConfig(touch_encoder="temporal"), touch_pretrain=False
    ),
    Experiment("no touch pretraining", touch_pretrain=False),
    Experiment("personality weight 50", overrides={"lambda_pi": 50.0}),
]


def main(scale: float) -> None:
    store = Store.load(STORE)
    cfg = load_config("train")
    out_path = REPORTS / "experiments.json"
    results: list[dict[str, Any]] = []
    for name, override in PROSODY_RUNS.items():
        started = time.time()
        seed_everything(cfg["seed"], cfg["threads"])
        net = MofBrainNet()
        train_prosody(net, store, {**cfg["prosody"], **override}, cfg["seed"])
        metrics = evaluate.speaker_metrics(net, store, "val")
        results.append(
            {
                "name": name,
                "kind": "tone",
                "eer": metrics["eer"],
                "min_dcf": metrics["min_dcf"],
                "mean_cosine": metrics["mean_cosine"],
                "seconds": round(time.time() - started),
            }
        )
        print(results[-1], flush=True)
        out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")

    for experiment in ABLATIONS:
        started = time.time()
        experiment.overrides = {"households_per_batch": 8, **experiment.overrides}
        out = MODELS.parent / "experiments" / str(len(results))
        net = fit(
            store,
            out,
            experiment,
            scale=scale,
            prosody_from=MODELS / "mofbrain.pt",
            touch_from=MODELS / "mofbrain.pt" if experiment.touch_pretrain else None,
        )
        table = evaluate.rollout(net, store, "val")
        persona, _ = evaluate.personality_metrics(table)
        results.append(
            {
                "name": experiment.name,
                "kind": "multitask",
                "va_mae": float(table[["va_err_v", "va_err_a"]].to_numpy().mean()),
                "policy_ce": float(table["ce"].mean()),
                "macro_f1": evaluate.touch_metrics(net, store, "val")["macro_f1"],
                **persona,
                "seconds": round(time.time() - started),
            }
        )
        print(results[-1], flush=True)
        out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.5)
