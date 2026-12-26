# ADR 0002 — Where the implementation departs from the PRD, and why

| PRD says | We do | Reason |
|---|---|---|
| Emotion head `Linear(96→2)` | `tanh(W h + A π)` | The rulebook rest point is `a(π)=A π`; the GRU never sees `π`, so the head needs it. |
| `P_t = softmax(π_t)` | `P_t = π_t` (already a softmax mixture) | A second softmax flattens a simplex vector; JS divergence ≥ 0.10 would be unreachable. |
| Pool attention output | Residual + LayerNorm before mean pooling | With touch as query and 4 context values, attention output alone drops the touch content. |
| Event-type embedding | Only sensor-observable categories (touch, noise, flip, pick-up, set-down) | Feeding the touch class would leak the label the touch encoder must learn. |
| 6 touch classes | 5 (`stroke_head, hug, pat_tap, play, rough_handling`) | The PRD mapping table and "merge to 5 events" define five. |
| AMP training | float32 | CPU-only machine without fast bfloat16. |
| Prosody trained jointly | Pre-trained, then small-LR triplet-only updates | Keeps the multi-task gradient from collapsing identity information. |
| Guard rejects any `text` field | Named exemption for SSE `token.text` and care-document `text` | The PRD's own API payloads use `text`; both sources are critic-approved or mentor/authored content. |
| `household_id` on prosody rows | First household a speaker owns; full casting in `households.parquet` | 91 speakers are reused across 160 households. |
| VA head target includes follow-up praise | Target is the state after the episode's primary event | One model step per episode. |

The loader also needs a `centroid` input in the step graph, so re-enrolment never needs re-export.
