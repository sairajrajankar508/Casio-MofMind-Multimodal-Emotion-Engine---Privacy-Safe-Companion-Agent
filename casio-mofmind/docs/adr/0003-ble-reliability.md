# ADR 0003 — XOR parity on the BLE link

**Context.** 20-byte MTU, 2% loss and 50–300 ms delay, with a 400 ms P95 budget. A snapshot is about
a dozen chunks, so plain retransmission would add a second round trip to roughly one message in five.

**Decision.** Compress, encrypt, chunk into 18-byte bodies, add one XOR parity chunk per five chunks,
retransmit selectively only when a group loses two or more.

**Consequences.** ~20% more chunks on air; almost all single losses are repaired without delay.
