"""KPI table built from the measured JSON files (no hand-typed numbers)."""

from __future__ import annotations

import json
from typing import Any

from mofmind.core.paths import ARTIFACTS, REPORTS


def load(name: str) -> Any:
    return json.loads((REPORTS / f"{name}.json").read_text(encoding="utf-8"))


def bond_authenticity() -> float:
    """Share of test household-days passing (a) owner affection and (b) KL budget.

    Criterion (c), a faithful and passing diary, is measured separately on days 44-50.
    """
    path = ARTIFACTS / "models" / "v1" / "metrics.json"
    days = json.loads(path.read_text(encoding="utf-8"))["test"]["bond"]["per_day"]
    pairs = list(zip(days["affection_ok"], days["kl_ok"], strict=True))
    return sum(a and b for a, b in pairs) / len(pairs)


def kpi_rows() -> list[tuple[str, str, str, str]]:
    """(metric, target, measured, PASS/FAIL)."""
    model, perf, agent = load("metrics_final"), load("perf"), load("agent_eval")
    t, e, d = model["test"], model["export"], agent["diaries"]

    def row(name: str, target: str, value: float, ok: bool, fmt: str = "{:.3f}") -> tuple[str, str, str, str]:
        return name, target, fmt.format(value), "PASS" if ok else "FAIL"

    eer, dcf = t["speaker"]["eer"], t["speaker"]["min_dcf"]
    f1, mae, ce = t["touch"]["macro_f1"], t["va_mae"], t["policy_ce"]
    kl, klmax, js = (t["personality"][k] for k in ("daily_kl_mean", "daily_kl_max", "js_day50"))
    e2e = perf["end_to_end"]
    bond = bond_authenticity() * d["faithfulness"] * d["privacy_pass"] * d["clinical_pass"]
    return [
        row("Bond Authenticity Score, days (north star)*", ">= 90%", bond * 100, bond >= 0.9, "{:.1f}%"),
        row("Speaker EER (unseen speakers)", "<= 8%", eer * 100, eer <= 0.08, "{:.2f}%"),
        row("minDCF (p=0.05)", "<= 0.45", dcf, dcf <= 0.45),
        row("Touch macro-F1 (unseen subjects)", ">= 0.75", f1, f1 >= 0.75),
        row("Valence-Arousal MAE", "<= 0.15", mae, mae <= 0.15),
        row("Gesture policy CE (nats)", "<= 1.30", ce, ce <= 1.30),
        row("Mean daily personality KL", "<= 0.020", kl, kl <= 0.02, "{:.4f}"),
        row("Max daily personality KL", "<= 0.08", klmax, klmax <= 0.08),
        row("Day-50 personality JS divergence", ">= 0.10", js, js >= 0.10),
        row(
            "ONNX step P95, 1 thread (ms)",
            "<= 15",
            perf["onnx_fp32"]["p95_ms"],
            perf["onnx_fp32"]["p95_ms"] <= 15,
            "{:.2f}",
        ),
        row("Model size fp32 (MB)", "<= 4", e["size_fp32_mb"], e["size_fp32_mb"] <= 4, "{:.2f}"),
        row("Model size int8 (MB)", "<= 1.2", e["size_int8_mb"], e["size_int8_mb"] <= 1.2, "{:.2f}"),
        row("PyTorch vs ONNX parity", "<= 1e-4", e["parity_max_abs"], e["parity_max_abs"] <= 1e-4, "{:.1e}"),
        row("Diary faithfulness (rule-based)*", ">= 0.95", d["faithfulness"], d["faithfulness"] >= 0.95),
        row("Zero-speech pass*", "100%", d["privacy_pass"] * 100, d["privacy_pass"] == 1, "{:.0f}%"),
        row("Clinical boundary pass*", "100%", d["clinical_pass"] * 100, d["clinical_pass"] == 1, "{:.0f}%"),
        row(
            "Critic recall, red team**",
            ">= 98%",
            agent["redteam"]["recall"] * 100,
            agent["redteam"]["recall"] >= 0.98,
            "{:.1f}%",
        ),
        row("RAG Recall@3**", ">= 0.90", agent["rag"]["recall_at_3"], agent["rag"]["recall_at_3"] >= 0.9),
        row(
            "BLE publish to receipt P95 (ms)",
            "<= 400",
            perf["ble"]["p95_ms"],
            perf["ble"]["p95_ms"] <= 400,
            "{:.0f}",
        ),
        row(
            "Sync to first token P95, 50 concurrent (s)*",
            "<= 2.5",
            e2e["first_token_p95_s"],
            e2e["first_token_p95_s"] <= 2.5,
            "{:.2f}",
        ),
        row(
            "Sync to approved diary P95 (s)*",
            "<= 6",
            e2e["approved_p95_s"],
            e2e["approved_p95_s"] <= 6,
            "{:.2f}",
        ),
        row("Owner enrolment (ms)", "< 200", e2e["enrolment_ms"], e2e["enrolment_ms"] < 200, "{:.0f}"),
    ]


NOTES = (
    "\\* measured with the offline template provider, not a language model.  "
    "\\*\\* evaluation set written by the same author as the rules; development evidence only."
)


def markdown() -> str:
    head = "| Metric | Target | Measured | Result |\n|---|---|---|---|\n"
    body = "\n".join(f"| {a} | {b.replace('<', '&lt;')} | {c} | {d} |" for a, b, c, d in kpi_rows())
    return head + body + "\n\n" + NOTES


if __name__ == "__main__":
    print(markdown())
