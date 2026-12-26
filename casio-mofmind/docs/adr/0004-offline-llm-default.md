# ADR 0004 — Deterministic offline provider as default

**Context.** No LLM API key or local model is available on the build machine.

**Decision.** `configs/agents.yaml` defaults to `provider: fake`, a template writer behind the same
`LLMProvider` interface. `anthropic` and `ollama` providers are a config change.

**Consequences.** Tests and the demo are reproducible and free. Faithfulness, pass rates and latency
measured this way describe the pipeline and the template writer, **not** a real language model.
