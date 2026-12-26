"""Command line: ``python -m mofmind.cli <step>`` (the Makefile targets call this)."""

from __future__ import annotations

import argparse
import asyncio
import json
from typing import Any

from mofmind.core.paths import ARTIFACTS, INDEX, MODELS, RAW, STORE


def cmd_data(args: argparse.Namespace) -> None:
    from mofmind.data import timeline
    from mofmind.features import prosody, tactile

    if args.force or not (STORE / "tactile_interaction_sequences.parquet").exists():
        print("tactile captures:", len(tactile.build(RAW, STORE)))
    if args.force or not (STORE / "owners_and_strangers_prosody.parquet").exists():
        print("prosody clips:", len(prosody.build(RAW, STORE, workers=args.workers)))
    print(timeline.build(STORE))


def cmd_triplets(args: argparse.Namespace) -> None:
    from mofmind.features import triplets

    table = triplets.build(STORE)
    print(f"triplets: {len(table)}; same sex and age band: {table['same_sex_age'].mean():.1%}")


def cmd_train(args: argparse.Namespace) -> None:
    from mofmind.models.dataset import Store
    from mofmind.models.trainer import fit

    fit(Store.load(STORE), MODELS, scale=args.scale)


def cmd_export(args: argparse.Namespace) -> None:
    from mofmind.models.dataset import Store
    from mofmind.models.evaluate import evaluate
    from mofmind.models.export import export_all
    from mofmind.models.trainer import load_checkpoint

    net, _ = load_checkpoint(MODELS / "mofbrain.pt")
    metrics: dict[str, Any] = {
        "export": export_all(net, MODELS),
        "test": evaluate(net, Store.load(STORE), "test"),
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    summary = {k: v for k, v in metrics["test"].items() if k != "bond"}
    print(json.dumps({"export": metrics["export"], "test": summary}, indent=1))


def cmd_index(args: argparse.Namespace) -> None:
    import faiss

    from mofmind.agents.evaluate import rag_recall
    from mofmind.rag.retriever import build_retriever

    retriever = build_retriever()
    INDEX.mkdir(parents=True, exist_ok=True)
    faiss.write_index(retriever.index.faiss, str(INDEX / "care.faiss"))
    ids = [c.doc_id for c in retriever.index.chunks]
    (INDEX / "chunks.json").write_text(json.dumps(ids), encoding="utf-8")
    result = rag_recall(retriever)
    print(f"indexed {len(ids)} chunks; recall@3 = {result['recall_at_3']:.3f}")


def cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    uvicorn.run("mofmind.api.main:app", host=args.host, port=args.port, log_level="info")


def cmd_demo(args: argparse.Namespace) -> None:
    from mofmind.runtime.emulator import push_days

    asyncio.run(push_days(args.url, args.days, args.households))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mofmind")
    sub = parser.add_subparsers(dest="command", required=True)
    data = sub.add_parser("data", help="feature store and 50-day timelines")
    data.add_argument("--force", action="store_true")
    data.add_argument("--workers", type=int, default=4)
    data.set_defaults(func=cmd_data)
    sub.add_parser("triplets").set_defaults(func=cmd_triplets)
    train = sub.add_parser("train")
    train.add_argument("--scale", type=float, default=1.0, help="shrink step counts for smoke runs")
    train.set_defaults(func=cmd_train)
    sub.add_parser("export", help="ONNX, int8, parity, latency and test metrics").set_defaults(
        func=cmd_export
    )
    sub.add_parser("index").set_defaults(func=cmd_index)
    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.set_defaults(func=cmd_serve)
    demo = sub.add_parser("demo", help="device emulator against a running service")
    demo.add_argument("--url", default="http://127.0.0.1:8000")
    demo.add_argument("--days", type=int, default=7)
    demo.add_argument("--households", type=int, default=1)
    demo.set_defaults(func=cmd_demo)
    args = parser.parse_args(argv)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
