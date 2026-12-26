"""Agent KPIs on 20 test households x 7 days, red team, RAG recall and 5 annotated diaries."""

from __future__ import annotations

import asyncio
import json

import pandas as pd

from mofmind.agents import evaluate, scenarios
from mofmind.agents.critic import PrivacyAndClinicalCritic
from mofmind.agents.graph import MofLifeAgent
from mofmind.agents.providers.fake import FakeProvider
from mofmind.agents.tools import TrajectoryStore
from mofmind.core.paths import MANUALS, MODELS, REPORTS, STORE
from mofmind.rag.retriever import build_retriever
from mofmind.runtime.emulator import Device, load_households

EVAL_DAYS = list(range(44, 51))


async def main() -> None:
    retriever = build_retriever()
    rules = {d["doc_id"]: d.get("applies_when", {}) for d in json.loads(MANUALS.read_text(encoding="utf-8"))}
    rows = []
    for house in load_households(STORE, "test", 20):
        device = Device(house, MODELS, first_day=30)
        days = {day: await device.run_day(day) for day in range(30, 51)}
        agent = MofLifeAgent(TrajectoryStore(), retriever, FakeProvider())
        rows += await evaluate.diary_eval(agent, house.moflin_id, days, EVAL_DAYS, rules)
        print(house.moflin_id, "done", flush=True)

    result = {
        "embedder": type(retriever.index.embedder).__name__,
        "diaries": evaluate.summarise(rows),
        "redteam": await evaluate.redteam(PrivacyAndClinicalCritic()),
        "rag": evaluate.rag_recall(retriever),
    }
    REPORTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_json(REPORTS / "diaries.jsonl", orient="records", lines=True, force_ascii=False)
    (REPORTS / "agent_eval.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (REPORTS / "annotated_diaries.md").write_text(await scenarios.run_scenarios(retriever), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items()}, indent=1)[:3000])


if __name__ == "__main__":
    asyncio.run(main())
