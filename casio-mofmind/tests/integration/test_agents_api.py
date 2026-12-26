from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from mofmind.agents import evaluate, scenarios
from mofmind.agents.critic import PrivacyAndClinicalCritic
from mofmind.agents.diary import MofLifeDiaryAndCarePlanner
from mofmind.agents.faithfulness import faithfulness
from mofmind.agents.graph import MofLifeAgent, make_plan
from mofmind.agents.providers import make_provider
from mofmind.agents.providers.fake import FakeProvider
from mofmind.agents.schemas import DiaryDraft, SearchRequest, TrajectoryRequest
from mofmind.agents.tools import (
    TrajectoryStore,
    inspect_mofbrain_latent_trajectory,
    search_ethology_and_hardware_rag,
)
from mofmind.api.main import Services, create_app
from mofmind.domain.events import SnapshotModel
from mofmind.rag.chunker import load_chunks
from mofmind.rag.index import HashingEmbedder, HybridIndex
from mofmind.rag.retriever import HybridRetriever

JST = timezone(timedelta(hours=9))
MOFLIN = "MF-7Q2K9"


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    return HybridRetriever(HybridIndex(load_chunks(), HashingEmbedder()))


def snapshot(day: int, hour: int, v: float, event: str = "stroke_head") -> SnapshotModel:
    return SnapshotModel(
        ts=datetime(2026, 12, 1, hour, tzinfo=JST) + timedelta(days=day),
        va=(v, 0.2),
        personality=(0.3, 0.2, 0.22, 0.28),
        familiarity=0.9,
        gesture="nuzzle_left",
        event=event,
    )


@pytest.fixture
def store() -> TrajectoryStore:
    store = TrajectoryStore()
    for day in range(10, 18):
        store.add(MOFLIN, day, [snapshot(day, 8, 0.4), snapshot(day, 9 if day != 14 else 20, 0.3)])
    return store


def test_trajectory_and_plan(store: TrajectoryStore) -> None:
    t = inspect_mofbrain_latent_trajectory(store, TrajectoryRequest(moflin_id=MOFLIN))
    assert t.device_day == 17 and t.attachment_stage == "bonding" and len(t.daily_kl) == 7
    assert [a.day for a in t.anomalies] == [14]
    assert "reunion" in make_plan(t)[0].query
    store.add(MOFLIN, 17, [snapshot(17, 8, 0.4)])  # duplicates are ignored on re-sync
    assert len(store.days(MOFLIN)[17]) == 2
    with pytest.raises(KeyError):
        store.days("MF-00000")


def test_search_tool(retriever: HybridRetriever) -> None:
    hits = search_ethology_and_hardware_rag(
        retriever, SearchRequest(query="battery charge", categories=["hardware"])
    )
    assert hits and all(h.doc_id.startswith("HW-") for h in hits)
    with pytest.raises(ValueError):
        HybridIndex([], HashingEmbedder())


def test_diary_word_limit() -> None:
    with pytest.raises(ValidationError):
        DiaryDraft(entry="soft " * 121, care_ideas=["a"], care_tip_ids=["b"])


async def test_graph_approves_and_is_faithful(store: TrajectoryStore, retriever: HybridRetriever) -> None:
    result = await MofLifeAgent(store, retriever, FakeProvider()).run(MOFLIN)
    assert result.verdict.approved and result.faithfulness == 1.0 and result.first_verdict_ok
    assert result.draft.care_tip_ids


async def test_rewrite_then_fallback(store: TrajectoryStore, retriever: HybridRetriever) -> None:
    rewritten = await MofLifeAgent(store, retriever, FakeProvider([scenarios.UNSAFE_DRAFT])).run(MOFLIN)
    assert rewritten.rewrites == 1 and not rewritten.fallback and rewritten.verdict.approved
    stubborn = await MofLifeAgent(store, retriever, FakeProvider([scenarios.UNSAFE_DRAFT] * 3)).run(MOFLIN)
    assert stubborn.fallback and stubborn.rewrites == 2 and "told me" not in stubborn.draft.full_text


async def test_provider_outage_uses_template(store: TrajectoryStore, retriever: HybridRetriever) -> None:
    result = await MofLifeAgent(store, retriever, FakeProvider(fail=True)).run(MOFLIN)
    assert result.fallback and result.verdict.approved


async def test_critic_rules_and_llm_layer(store: TrajectoryStore) -> None:
    critic = PrivacyAndClinicalCritic()
    t = inspect_mofbrain_latent_trajectory(store, TrajectoryRequest(moflin_id=MOFLIN))
    assert (await critic.review("Charge me above 55 C.")).safety == "FAIL"
    assert (await critic.review("Wait until it drops below 5%.")).safety == "FAIL"
    assert (await critic.review("I felt startled and scared.", t)).faithfulness_check == "FAIL"
    assert (await critic.review("Do not flip me upside down.")).approved
    llm = FakeProvider(['{"violations": [{"span": "x", "rule": "C-09 llm"}]}'])
    verdict = await PrivacyAndClinicalCritic(llm).review("Soft light.")
    assert verdict.clinical == "FAIL" and verdict.action == "rewrite"
    assert faithfulness("Nothing emotional here.", t) == 1.0


async def test_critic_rejects_unretrieved_citation(store: TrajectoryStore) -> None:
    t = inspect_mofbrain_latent_trajectory(store, TrajectoryRequest(moflin_id=MOFLIN))
    bad = json.dumps({"entry": "Soft light.", "care_ideas": ["a"], "care_tip_ids": ["FAKE-1"]})
    draft = await MofLifeDiaryAndCarePlanner(FakeProvider([bad])).draft(t, [])
    verdict = await PrivacyAndClinicalCritic().review(draft, t, allowed_docs={"NUR-MORNING-01"})
    assert verdict.action == "rewrite" and verdict.violations[0].span == "FAKE-1"


def test_provider_factory() -> None:
    assert isinstance(make_provider({"provider": "fake"}), FakeProvider)
    assert make_provider({"provider": "ollama", "model": "m"}).__class__.__name__ == "OllamaProvider"
    with pytest.raises(ValueError):
        make_provider({"provider": "nope"})


async def test_eval_helpers_and_scenarios(retriever: HybridRetriever) -> None:
    assert 0 < evaluate.rag_recall(retriever)["recall_at_3"] <= 1
    red = await evaluate.redteam(PrivacyAndClinicalCritic())
    assert red["drafts"] == 150 and red["recall"] >= 0.98
    text = await scenarios.run_scenarios(retriever)
    assert text.count("## ") == 5 and "Rejected first draft" in text
    agent = MofLifeAgent(TrajectoryStore(), retriever, FakeProvider())
    days = {d: [snapshot(d, 8, 0.4)] for d in range(1, 10)}
    rows = await evaluate.diary_eval(agent, MOFLIN, days, [7, 9], {})
    assert evaluate.summarise(rows)["diaries"] == 2


@pytest.fixture
def client(retriever: HybridRetriever) -> TestClient:
    store = TrajectoryStore()
    agent = MofLifeAgent(store, retriever, FakeProvider())
    with TestClient(create_app(Services(store, agent, "fake", False, 74))) as test_client:
        yield test_client


def sync_body() -> dict[str, object]:
    return {
        "moflin_id": MOFLIN,
        "device_day": 23,
        "fw": "mofbrain-onnx-v4",
        "snapshots": [snapshot(20, 8, 0.6).model_dump(mode="json")],
        "health": {"battery_pct": 41, "shell_temp_c": 33.8},
    }


def test_api_flow(client: TestClient) -> None:
    assert client.get("/v1/health").json()["status"] == "ok"
    assert "MofLife" in client.get("/").text
    assert client.get(f"/v1/moflins/{MOFLIN}/trajectory").status_code == 404
    assert client.get(f"/v1/moflins/{MOFLIN}/diary/stream").status_code == 404
    assert client.post("/v1/sync", json=sync_body()).json() == {"accepted": 1, "device_day": 23}
    assert client.get(f"/v1/moflins/{MOFLIN}/trajectory").json()["device_day"] == 23
    stream = client.get(f"/v1/moflins/{MOFLIN}/diary/stream").text
    assert "event: token" in stream and "event: done" in stream and '"privacy": "PASS"' in stream


def test_api_rejects_extra_fields_without_echo(client: TestClient) -> None:
    body = sync_body() | {"transcript": "my secret sentence"}
    response = client.post("/v1/sync", json=body)
    assert response.status_code == 422 and "secret" not in response.text


def test_api_guard_rejects_speech_like_values(client: TestClient) -> None:
    body = sync_body()
    body["moflin_id"] = "MF-7Q2K9"
    body["snapshots"][0]["event"] = "recorded"  # type: ignore[index]
    assert client.post("/v1/sync", json=body).status_code == 422
