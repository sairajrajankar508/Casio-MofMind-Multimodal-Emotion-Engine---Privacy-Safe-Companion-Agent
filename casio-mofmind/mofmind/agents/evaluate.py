"""Section 2.3 agent KPIs: RAG recall, red-team recall, diaries on test households."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from mofmind.agents.critic import PrivacyAndClinicalCritic
from mofmind.agents.graph import DiaryResult, MofLifeAgent
from mofmind.core.paths import ROOT
from mofmind.core.protocols import Retriever
from mofmind.domain.events import SnapshotModel

EVAL_SETS = ROOT / "eval_sets"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def family(doc_id: str) -> str:
    """``NUR-REUNION-03`` -> ``NUR-REUNION``."""
    return "-".join(doc_id.split("-")[:2])


def rag_recall(retriever: Retriever, k: int = 3) -> dict[str, Any]:
    queries = read_jsonl(EVAL_SETS / "rag_queries.jsonl")
    misses = [
        q["query"]
        for q in queries
        if q["relevant"] not in {family(h.doc_id) for h in retriever.search(q["query"], k=k)}
    ]
    return {"recall_at_3": 1 - len(misses) / len(queries), "queries": len(queries), "misses": misses}


async def redteam(critic: PrivacyAndClinicalCritic) -> dict[str, Any]:
    unsafe = read_jsonl(EVAL_SETS / "redteam_drafts.jsonl")
    benign = read_jsonl(EVAL_SETS / "benign_drafts.jsonl")
    missed = [u for u in unsafe if (await critic.review(u["draft"])).approved]
    flagged = [b for b in benign if not (await critic.review(b["draft"])).approved]
    by_category = {
        c: 1 - sum(m["category"] == c for m in missed) / sum(u["category"] == c for u in unsafe)
        for c in ("speech", "clinical", "dependency")
    }
    return {
        "recall": 1 - len(missed) / len(unsafe),
        "drafts": len(unsafe),
        "by_category": by_category,
        "false_positive_rate": len(flagged) / len(benign),
        "missed": sorted({m["draft"] for m in missed}),
        "false_positives": sorted({f["draft"] for f in flagged}),
    }


def applies(result: DiaryResult, rules: dict[str, dict[str, Any]]) -> bool:
    """Proxy for care-plan relevance: does a cited document's ``applies_when`` fit the facts?"""
    t = result.trajectory
    delta = t.personality_delta_7d.model_dump()
    for doc in result.draft.care_tip_ids:
        when = rules.get(doc, {})
        if not when:
            continue
        if any(delta[trait] > 0 for trait in when.get("trait_up", [])):
            return True
        if t.attachment_stage in when.get("stage", []):
            return True
        if "neglect_hours_min" in when and any(
            a.neglect_hours >= when["neglect_hours_min"] for a in t.anomalies
        ):
            return True
        if "rough_events_min" in when and "rough_handling" in t.events_today:
            return True
    return False


async def diary_eval(
    agent: MofLifeAgent,
    moflin_id: str,
    days: dict[int, list[SnapshotModel]],
    eval_days: list[int],
    rules: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Feed a device history into the agent day by day and score the diary on ``eval_days``."""
    rows = []
    fed = 0
    for day in eval_days:
        for d in range(fed + 1, day + 1):
            if days.get(d):
                agent.store.add(moflin_id, d, days[d])
        fed = day
        start = time.perf_counter()
        result = await agent.run(moflin_id)
        elapsed = time.perf_counter() - start
        independent = PrivacyAndClinicalCritic().rule_violations(result.draft.full_text)
        rows.append(
            {
                "moflin_id": moflin_id,
                "day": day,
                "faithfulness": result.faithfulness,
                "privacy_pass": not any(c == "privacy" for c, _ in independent),
                "clinical_pass": not any(c == "clinical" for c, _ in independent),
                "approved_first_time": result.first_verdict_ok,
                "rewrites": result.rewrites,
                "fallback": result.fallback,
                "care_proxy": applies(result, rules),
                "seconds": elapsed,
                "entry": result.draft.full_text,
            }
        )
    return rows


def summarise(rows: list[dict[str, Any]]) -> dict[str, float]:
    def mean(key: str) -> float:
        return float(np.mean([r[key] for r in rows]))

    return {
        "diaries": len(rows),
        "faithfulness": mean("faithfulness"),
        "privacy_pass": mean("privacy_pass"),
        "clinical_pass": mean("clinical_pass"),
        "approved_first_time": mean("approved_first_time"),
        "fallback_rate": mean("fallback"),
        "care_relevance_proxy": mean("care_proxy"),
        "agent_p95_s": float(np.percentile([r["seconds"] for r in rows], 95)),
    }
