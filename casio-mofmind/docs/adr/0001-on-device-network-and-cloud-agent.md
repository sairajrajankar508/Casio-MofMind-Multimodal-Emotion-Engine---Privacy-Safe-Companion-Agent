# ADR 0001 — Tiny on-device network, cloud agent sees latent numbers only

**Status:** accepted

**Context.** Reactions need < 15 ms and no speech may leave the robot.

**Decision.** MofBrain-Net runs on device (ONNX). Only `va`, `personality`, `familiarity`, gesture and
event labels cross the BLE link, AES-GCM encrypted, in schemas with `extra='forbid'`.

**Consequences.** The agent cannot quote anyone: it never receives words. It also cannot describe
anything the latent state does not carry, which keeps diaries modest.
