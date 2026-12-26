"""CI privacy gates: no ASR imports, no text/audio columns, guarded payloads."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from pydantic import BaseModel

from mofmind.bus.ble_link import decode_event, encode_event
from mofmind.core.decorators import privacy_schema_guard
from mofmind.core.paths import ROOT, STORE
from mofmind.core.privacy import PrivacyViolation, inspect_payload
from mofmind.data.validation import privacy_column_violations
from mofmind.domain.events import HealthEvent

ASR_MODULES = {
    "whisper",
    "faster_whisper",
    "whisperx",
    "speech_recognition",
    "vosk",
    "deepspeech",
    "pocketsphinx",
    "nemo",
    "speechbrain",
    "assemblyai",
    "deepgram",
    "azure.cognitiveservices.speech",
    "google.cloud.speech",
}
ASR_NAMES = {"AutoModelForSpeechSeq2Seq", "Wav2Vec2ForCTC", "WhisperForConditionalGeneration"}


def imported(path: Path) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            names |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names |= {node.module} | {a.name for a in node.names}
        elif isinstance(node, ast.Constant) and node.value in ASR_MODULES:
            names.add(str(node.value))  # importlib.import_module("whisper")
    return names


def test_no_speech_to_text_imports() -> None:
    offenders = {}
    for folder in ("mofmind", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            bad = {
                n
                for n in imported(path)
                if n in ASR_NAMES or any(n == m or n.startswith(m + ".") for m in ASR_MODULES)
            }
            if bad:
                offenders[str(path)] = bad
    assert not offenders


def test_store_has_no_text_or_audio_columns(mini_store: Path) -> None:
    assert privacy_column_violations(mini_store) == []
    assert privacy_column_violations(STORE) == []


@pytest.mark.parametrize(
    "payload",
    [
        {"transcript": "hi"},
        {"nested": [{"utterance": 1}]},
        {"audio_b64": "AAAA"},
        {"user_text": "x"},
        {"note": "you said hello"},
        {"note": 'and "good night my friend"'},
        {"file": "clip.wav"},
        {"blob": b"RIFF"},
        {"src": "data:audio/wav;base64,AAA"},
        {"note": "I recorded it"},
    ],
)
def test_guard_rejects_speech_bearing_payloads(payload: dict[str, object]) -> None:
    with pytest.raises(PrivacyViolation):
        inspect_payload(payload)


def test_guard_allows_latent_numbers_and_named_exemption() -> None:
    inspect_payload({"va": [0.1, 0.2], "gesture": "nuzzle_left"})
    inspect_payload({"text": "a care document"}, allow_fields=("text",))


def test_guard_decorator_on_models_and_coroutines() -> None:
    class Leak(BaseModel):
        words: str = "x"

    @privacy_schema_guard
    def leak() -> Leak:
        return Leak()

    with pytest.raises(PrivacyViolation):
        leak()


async def test_async_guard() -> None:
    @privacy_schema_guard
    async def leak() -> dict[str, str]:
        return {"speech": "x"}

    with pytest.raises(PrivacyViolation):
        await leak()


def test_bus_round_trip_and_crafted_bytes() -> None:
    event = HealthEvent(kind="health", moflin_id="MF-7Q2K9", battery_pct=40, shell_temp_c=33.0)
    assert decode_event(encode_event(event)) == event
    crafted = b'{"kind":"health","moflin_id":"MF-7Q2K9","battery_pct":40,"shell_temp_c":33,"transcript":"hi"}'
    with pytest.raises(ValueError):
        decode_event(crafted)
