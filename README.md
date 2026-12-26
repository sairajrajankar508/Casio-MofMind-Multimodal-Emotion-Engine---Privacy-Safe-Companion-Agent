# MofMind: affective engine and privacy-bounded companion agent

A small on-device network (ONNX) recognises its owner by voice tone, reads touch, and keeps a slow-changing
personality. A cloud agent (LangGraph) turns only those numbers into a diary and care tips. No speech-to-text
exists anywhere in the system.

## Setup

```bash
python -m venv .venv && . .venv/Scripts/activate    # Linux/macOS: . .venv/bin/activate
pip install -e ".[dev]"
python scripts/download_data.py                     # CoST + CREMA-D, resumable
make data triplets train export index               # Windows: .\make.ps1 data triplets train export index
python -m mofmind.cli serve                         # http://127.0.0.1:8000
```

In a second terminal: `python -m mofmind.cli demo` replays a held-out household through the device emulator.

Python 3.12+ (built and tested on 3.14, Windows, CPU). `make test` and `make lint` run the checks.

## Results (test split: unseen speakers, subjects and households)

<!-- KPI:START -->
<!-- KPI:END -->

The test split was looked at once after the first training run; later changes were chosen on validation data.
First-run numbers are in `reports/metrics_first_run.json`.

## Layout

| Path | Content |
|---|---|
| `mofmind/` | features, data, models, runtime, bus, RAG, agents, API |
| `configs/` | training, rulebook, agent and privacy settings |
| `tests/` | unit, integration, privacy, latency |
| `reports/` | [final report](reports/final_report.md), [performance](reports/perf.md), [agent eval](reports/agent_eval_v1.md), figures, slides |
| `docs/adr/` | design decisions, including departures from the blueprint |

## Language model

The default provider is an offline template writer (`configs/agents.yaml`, `provider: fake`). `ollama` and
`anthropic` providers are included but **have not been run**.

## Not verified

Docker Compose, the Makefile, `make.ps1`, the CI workflow and the EDA notebook were written but not executed.

## Data licences

CoST is CC BY-NC-SA 4.0: **non-commercial use only**, which also applies to weights trained on it.
CREMA-D is distributed under the Open Database License. Care manuals in `data/manuals/` are synthetic.
