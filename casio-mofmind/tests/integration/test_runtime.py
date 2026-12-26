"""Device emulator, state machine, CLI and remote providers (HTTP mocked)."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from mofmind import cli
from mofmind.agents.providers.remote import OllamaProvider
from mofmind.agents.schemas import DiaryDraft
from mofmind.core.protocols import Message
from mofmind.core.state_machine import State
from mofmind.models import export, trainer
from mofmind.models.dataset import Store
from mofmind.runtime.emulator import Device, load_households


@pytest.fixture(scope="module")
def models(mini_store: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("emu")
    net = trainer.fit(Store.load(mini_store), out, scale=0.01)
    export.export_onnx(net, out)
    return out


async def test_device_emulator(mini_store: Path, models: Path) -> None:
    house = next(load_households(mini_store, "test", 1))
    device = Device(house, models)
    snapshots = [s for day in range(1, 7) for s in await device.run_day(day)]
    assert snapshots and device.actuator.history
    request = device.sync_request(6, snapshots)
    assert request.moflin_id.startswith("MF-")
    assert State.PLAY.within("awake.engaged") and not State.SLEEP.within("awake")


async def test_state_machine_protects_device(mini_store: Path, models: Path) -> None:
    from mofmind.runtime.emulator import observations

    house = next(load_households(mini_store, "test", 1))
    device = Device(house, models)
    obs = next(observations(house, 1))
    assert await device.machine.handle(obs, battery_pct=10) is None
    assert device.machine.state == State.LOW_BATTERY
    assert await device.machine.handle(obs, shell_temp_c=41.0) is None


async def test_ollama_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    draft = '{"entry": "Soft light.", "care_ideas": ["a"], "care_tip_ids": ["b"]}'

    async def fake_post(self: httpx.AsyncClient, url: str, json: object) -> httpx.Response:
        return httpx.Response(
            200, json={"message": {"content": f"sure: {draft}"}}, request=httpx.Request("POST", url)
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    result = await OllamaProvider().complete([Message("system", "s")], response_model=DiaryDraft)
    assert isinstance(result.parsed, DiaryDraft)
    assert (await OllamaProvider().complete([Message("system", "s")])).parsed is None


def test_cli_help() -> None:
    with pytest.raises(SystemExit):
        cli.main(["--help"])
