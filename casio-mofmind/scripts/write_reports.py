"""Fill report tables from the measured JSON files (re-run after any new measurement)."""

from __future__ import annotations

from results import load, markdown

from mofmind.core.paths import REPORTS, ROOT


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(r) + " |" for r in rows])


def fmt(value: object) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def experiments() -> str:
    runs = load("experiments")
    tone = [r for r in runs if r["kind"] == "tone"]
    multi = [r for r in runs if r["kind"] == "multitask"]
    parts = []
    for title, rows, keys in (
        ("Tone branch", tone, ["eer", "min_dcf", "mean_cosine"]),
        (
            "Multi-task",
            multi,
            ["va_mae", "policy_ce", "macro_f1", "daily_kl_mean", "daily_kl_max", "js_day50"],
        ),
    ):
        body = [[r["name"], *(fmt(r.get(k, "-")) for k in keys)] for r in rows]
        parts.append(f"**{title}** (validation split, shortened training)\n\n{table(['run', *keys], body)}")
    return "\n\n".join(parts)


def inject(path, marker: str, content: str) -> None:  # type: ignore[no-untyped-def]
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {marker}:START -->", f"<!-- {marker}:END -->"
    head, rest = text.split(start, 1)
    tail = rest.split(end, 1)[1]
    path.write_text(f"{head}{start}\n{content}\n{end}{tail}", encoding="utf-8")


def perf_report() -> str:
    p = load("perf")
    sections = [f"# Performance report\n\nMachine: `{p['machine']}` (laptop CPU, no GPU)."]
    for key in ("end_to_end", "onnx_fp32", "onnx_int8", "ble", "bus", "replay", "memory"):
        rows = [[k, fmt(v)] for k, v in p[key].items()]
        sections.append(f"## {key}\n\n{table(['measure', 'value'], rows)}")
    sections.append(
        "## Reading the numbers\n\n"
        "- `end_to_end` uses the offline template provider; a real language model will be slower.\n"
        "- int8 is smaller but **slower** than fp32 here, and its accuracy was not evaluated; ship fp32.\n"
        "- BLE is an in-process emulator with simulated loss and delay, not a radio.\n"
        "- `stuck_dropped` shows the bus dropping for a stuck subscriber instead of blocking publishers."
    )
    return "\n\n".join(sections) + "\n"


def agent_report() -> str:
    a = load("agent_eval")
    out = [
        "# Agent evaluation v1",
        "Provider: offline deterministic template writer. **No real language model, LLM judge or mentor "
        "rating was used.** Diaries cover days 44-50 of 20 test households.",
    ]
    for key in ("diaries", "redteam", "rag"):
        rows = [[k, fmt(v)] for k, v in a[key].items() if not isinstance(v, (list, dict))]
        out.append(f"## {key}\n\n{table(['measure', 'value'], rows)}")
    out.append("Missed retrieval queries: " + "; ".join(a["rag"]["misses"]))
    first = load("redteam_first_run")
    recall = first.get("recall", first.get("redteam", {}).get("recall"))
    out.append(
        "## Caveats\n\n"
        f"- First red-team run recall was {recall:.2%}. The rules were then fixed against the same set, "
        "so the final figure is not an independent test.\n"
        "- Red-team and retrieval sets were written by the author of the rules.\n"
        "- `care_relevance_proxy` is a keyword proxy, not the 1-5 rubric in the PRD.\n"
        "- Five annotated diaries: [annotated_diaries.md](annotated_diaries.md)."
    )
    return "\n\n".join(out) + "\n"


if __name__ == "__main__":
    (REPORTS / "perf.md").write_text(perf_report(), encoding="utf-8")
    (REPORTS / "agent_eval_v1.md").write_text(agent_report(), encoding="utf-8")
    inject(ROOT / "README.md", "KPI", markdown())
    inject(REPORTS / "final_report.md", "KPI", markdown())
    inject(REPORTS / "final_report.md", "EXP", experiments())
    print("reports written")
