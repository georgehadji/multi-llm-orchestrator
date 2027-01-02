"""OPENAI_API_KEY alone is enough to run: OpenAI models are then called directly."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.budget import Budget
from orchestrator.cache import DiskCache
from orchestrator.domain.model_registry import resolve_retired
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.llm_client import AuthenticationError, UnifiedClient
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import Model, TaskType, get_provider

pytestmark = pytest.mark.unit


@pytest.fixture
def keys(monkeypatch):
    def only(**present):
        for name in ("OPENROUTER_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        for name, value in present.items():
            monkeypatch.setenv(name, value)

    return only


def _client(tmp_path):
    client = UnifiedClient(cache=DiskCache(tmp_path / "c.db"))
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
    )
    raw = MagicMock()
    raw.client.with_options.return_value.chat.completions.create = create
    return client, raw, create


def test_no_key_at_all_is_an_error_that_names_the_accepted_keys(keys):
    keys()
    with pytest.raises(AuthenticationError, match="OPENAI_API_KEY"):
        UnifiedClient()


async def test_client_for_openai_points_at_openai(keys, tmp_path):
    keys(OPENAI_API_KEY="sk-test")
    client, _, _ = _client(tmp_path)
    direct = await client._get_client_for_model(Model.GPT_4O_MINI)
    assert direct.client.base_url.host == "api.openai.com"
    await client.close()


async def test_openrouter_is_still_used_when_its_key_is_set(keys, tmp_path):
    keys(OPENAI_API_KEY="sk-test", OPENROUTER_API_KEY="sk-or-test")
    client, _, _ = _client(tmp_path)
    routed = await client._get_client_for_model(Model.GPT_4O_MINI)
    assert routed.client.base_url.host == "openrouter.ai"
    await client.close()


@pytest.mark.parametrize(
    ("model", "temperature"), [(Model.GPT_4O_MINI, 0.2), (Model.GPT_5_2, None)]
)
async def test_direct_request_uses_openai_names(keys, tmp_path, monkeypatch, model, temperature):
    keys(OPENAI_API_KEY="sk-test")
    client, raw, create = _client(tmp_path)
    monkeypatch.setattr(client, "_get_openai_client", AsyncMock(return_value=raw))

    await client.call(model, "hello", max_tokens=50, temperature=0.2, bypass_cache=True)

    sent = create.await_args.kwargs
    assert sent["model"] == model.value.removeprefix("openai/")
    assert sent["max_completion_tokens"] == 50
    assert "max_tokens" not in sent
    assert sent.get("temperature") == temperature


def test_only_models_the_key_can_reach_are_available(keys, tmp_path):
    keys(OPENAI_API_KEY="sk-test")
    client, _, _ = _client(tmp_path)
    assert client.is_available(Model.GPT_4O_MINI)
    for model in (
        Model.CLAUDE_SONNET_5,
        Model.DEEPSEEK_V4_FLASH,
        Model.GPT_OSS_120B,  # open weights, not served by OpenAI
        Model.GPT_5_1_CODEX_MAX,  # Responses API only
        Model.GPT_5_5_PRO,  # Responses API only
    ):
        assert not client.is_available(model), model


@pytest.mark.parametrize(
    ("key", "provider"), [("OPENAI_API_KEY", "openai"), ("DEEPSEEK_API_KEY", "deepseek")]
)
async def test_selection_stays_with_the_provider_of_the_only_key(keys, tmp_path, key, provider):
    keys(**{key: "sk-test"})
    orch = Orchestrator(
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
        budget=Budget(max_usd=1),
    )
    for task_type in TaskType:
        if task_type in (TaskType.IMAGE_GEN, TaskType.VIDEO_GEN):
            continue
        models = orch._selector.available_models(task_type)
        assert models, task_type
        # A retired model counts as the one that is called in its place.
        called = {get_provider(resolve_retired(m.value, m)[1]) for m in models}
        assert called == {provider}, task_type
    assert get_provider(orch._selector.decomposition_model("")) == provider


async def test_failed_deepseek_call_reports_its_own_error(keys, tmp_path, monkeypatch):
    keys(DEEPSEEK_API_KEY="sk-test")
    client, _, _ = _client(tmp_path)
    monkeypatch.setattr(
        client, "_dispatch", AsyncMock(side_effect=RuntimeError("deepseek is down"))
    )
    with pytest.raises(RuntimeError, match="deepseek is down"):
        await client.call(Model.DEEPSEEK_V4_FLASH, "hello", bypass_cache=True)
