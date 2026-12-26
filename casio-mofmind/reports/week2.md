# Week 2: network, training and export

**Done:** tone encoder, affective core, heads and losses; ONNX export (opset 17) and dynamic int8; parity and
latency checks; model selection on validation data (`tuning.json`).

**Learned:** the first run overfit the tone branch (test EER 12.3%). Fewer steps, feature noise and a speaker
cosine-softmax term fixed most of it. The blueprint's temporal-only touch encoder plateaued near 0.68
macro-F1 on validation; adding spatial convolution reached about 0.71, still short of 0.75.
