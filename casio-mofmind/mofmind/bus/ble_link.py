"""BLE link emulator: AES-GCM, 20-byte MTU chunking, delay, loss, parity and retries.

Frame layout (20 bytes max): ``seq (1) | index (1) | payload (<=18)``.
One XOR parity chunk per group of five data chunks repairs a single loss without a
round trip; anything worse is retransmitted selectively.
"""

from __future__ import annotations

import asyncio
import os
import random
import zlib
from dataclasses import dataclass

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from mofmind.bus.event_bus import EventBus
from mofmind.bus.topics import Topic
from mofmind.core.decorators import privacy_schema_guard
from mofmind.core.metrics import METRICS, Metrics
from mofmind.domain.events import BUS_EVENT, DiaryRequested, HealthEvent, SnapshotEvent

MTU = 20
HEADER = 2
BODY = MTU - HEADER
GROUP = 5
MAX_CHUNKS = 255


class LinkError(RuntimeError):
    """The message could not be delivered within the retry budget."""


@dataclass(slots=True, frozen=True)
class LinkConfig:
    delay_min_s: float = 0.05
    delay_max_s: float = 0.30
    loss: float = 0.02
    max_retries: int = 5


def _xor(chunks: list[bytes]) -> bytes:
    out = bytearray(BODY)
    for chunk in chunks:
        for i, byte in enumerate(chunk):
            out[i] ^= byte
    return bytes(out)


def seal(key: bytes, topic: Topic, payload: bytes) -> bytes:
    """Compress then encrypt; the topic is bound as associated data."""
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, zlib.compress(payload, 9), topic.value.encode())


def unseal(key: bytes, topic: Topic, blob: bytes) -> bytes:
    return zlib.decompress(AESGCM(key).decrypt(blob[:12], blob[12:], topic.value.encode()))


def chunk(blob: bytes) -> list[bytes]:
    framed = len(blob).to_bytes(3, "big") + blob
    parts = [framed[i : i + BODY] for i in range(0, len(framed), BODY)]
    if len(parts) > MAX_CHUNKS:
        raise LinkError(f"payload too large for one message: {len(blob)} bytes")
    parts[-1] = parts[-1].ljust(BODY, b"\0")
    return parts


def reassemble(parts: list[bytes]) -> bytes:
    framed = b"".join(parts)
    return framed[3 : 3 + int.from_bytes(framed[:3], "big")]


class BleLink:
    """Device-to-cloud link wrapping an :class:`EventBus` with an unreliable radio."""

    def __init__(
        self,
        bus: EventBus,
        key: bytes,
        config: LinkConfig | None = None,
        seed: int | None = None,
        metrics: Metrics = METRICS,
    ) -> None:
        if len(key) not in (16, 24, 32):
            raise ValueError("AES-GCM key must be 16, 24 or 32 bytes")
        self.bus = bus
        self._key = key
        self.config = config or LinkConfig()
        self._rng = random.Random(seed)
        self.metrics = metrics
        self._seq = 0

    async def _radio(self, frames: dict[int, bytes]) -> dict[int, bytes]:
        await asyncio.sleep(self._rng.uniform(self.config.delay_min_s, self.config.delay_max_s))
        kept = {i: f for i, f in frames.items() if self._rng.random() >= self.config.loss}
        self.metrics.inc("ble.chunks_sent", len(frames))
        self.metrics.inc("ble.chunks_lost", len(frames) - len(kept))
        return kept

    async def _transfer(self, data: list[bytes]) -> list[bytes]:
        self._seq = (self._seq + 1) % 256
        n = len(data)
        groups = [data[i : i + GROUP] for i in range(0, n, GROUP)]
        parity = {n + g: _xor(members) for g, members in enumerate(groups)}
        pending = {**dict(enumerate(data)), **parity}
        received: dict[int, bytes] = {}
        for attempt in range(self.config.max_retries + 1):
            frames = {i: bytes((self._seq, i % 256)) + body for i, body in pending.items()}
            for i, frame in (await self._radio(frames)).items():
                received[i] = frame[HEADER:]
            for g in range(len(groups)):
                members = range(g * GROUP, min((g + 1) * GROUP, n))
                missing = [i for i in members if i not in received]
                if len(missing) == 1 and n + g in received:
                    others = [received[i] for i in members if i != missing[0]]
                    received[missing[0]] = _xor([*others, received[n + g]])
                    self.metrics.inc("ble.parity_repairs")
            pending = {i: data[i] for i in range(n) if i not in received}
            if not pending:
                return [received[i] for i in range(n)]
            if attempt < self.config.max_retries:
                self.metrics.inc("ble.retries")
        self.metrics.inc("ble.failed_messages")
        raise LinkError(f"{len(pending)} chunks lost after {self.config.max_retries} retries")

    async def publish(self, topic: Topic, payload: bytes) -> None:
        """Encrypt, send over the radio, decrypt on the far side and put on the bus."""
        blob = reassemble(await self._transfer(chunk(seal(self._key, topic, payload))))
        await self.bus.publish(topic, unseal(self._key, topic, blob))

    async def publish_event(self, event: SnapshotEvent | HealthEvent | DiaryRequested) -> None:
        topics = {
            "snapshot": Topic.LATENT_SNAPSHOT,
            "health": Topic.DEVICE_HEALTH,
            "diary_requested": Topic.APP_REQUEST,
        }
        await self.publish(topics[event.kind], encode_event(event))


@privacy_schema_guard
def _guarded(
    event: SnapshotEvent | HealthEvent | DiaryRequested,
) -> SnapshotEvent | HealthEvent | DiaryRequested:
    return event


def encode_event(event: SnapshotEvent | HealthEvent | DiaryRequested) -> bytes:
    """Privacy-checked JSON encoding of a bus event."""
    checked: SnapshotEvent | HealthEvent | DiaryRequested = _guarded(event)
    return checked.model_dump_json().encode()


def decode_event(payload: bytes) -> SnapshotEvent | HealthEvent | DiaryRequested:
    """Cloud side: validate with the discriminated union and re-check privacy."""
    event: SnapshotEvent | HealthEvent | DiaryRequested = _guarded(BUS_EVENT.validate_json(payload))
    return event
