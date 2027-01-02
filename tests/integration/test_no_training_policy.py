"""A no-training policy runs on tagged models, and limits where the data is sent."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.application.decomposer_service import decompose_project
from orchestrator.application.model_profile_builder import build_default_profiles
from orchestrator.budget import Budget
from orchestrator.cache import DiskCache
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import Model, TaskType
from orchestrator.policy import EnforcementMode, Policy, PolicySet
from orchestrator.project_mgmt.file import load_project_file

pytestmark = pytest.mark.integration

_PROJECTS = Path(__file__).resolve().parents[2] / "projects"
# Refused before any policy is read: one is over the length limit, one is for the
# website generator and has another format.
_EXCLUDED = {"hyperagent_website_factory", "website_factory_example"}
# Its own 500 ms latency limit rules out every model, whatever the training rule says.
_EXCLUDED.add("polytonic_ocr")
_FILES = sorted(p for p in _PROJECTS.glob("*.yaml") if p.stem not in _EXCLUDED)
_DENY = {"data_collection": "deny"}


@pytest.fixture
async def make(tmp_path, monkeypatch):
    """Factory for a real Orchestrator holding the given keys and policies."""
    made = []

    def _make(*policies, node_policies=None, **keys):
        for name in ("OPENROUTER_API_KEY", "DEEPSEEK_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(name, raising=False)
        for name, value in keys.items():
            monkeypatch.setenv(name, value)
        orch = Orchestrator(
            budget=Budget(max_usd=5),
            cache=DiskCache(tmp_path / f"c{len(made)}.db"),
            state_manager=StateManager(tmp_path / f"s{len(made)}.db"),
        )
        policy_set = PolicySet(
            global_policies=list(policies), node_policies=dict(node_policies or {})
        )
        orch._c.policy_guard.get_policy_set = lambda: policy_set
        made.append(orch)
        return orch

    yield _make
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


def _no_training(**kwargs) -> Policy:
    return Policy(name="no_training", allow_training_on_output=False, **kwargs)


def _capture(client):
    """Replace the network layer; returns the mock that receives each request."""
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
    )
    raw = MagicMock()
    raw.client.with_options.return_value.chat.completions.create = create
    client._get_client_for_model = AsyncMock(return_value=raw)
    return create


def test_only_listed_models_are_tagged():
    profiles = build_default_profiles()
    assert "no_train" in profiles[Model.CLAUDE_SONNET_5].compliance_tags
    untagged = [m for m, p in profiles.items() if "no_train" not in p.compliance_tags]
    assert untagged
    assert not [m for m, p in profiles.items() if m.value.endswith(":free") and p.compliance_tags]


async def test_openrouter_requests_refuse_data_collection(make):
    orch = make(_no_training(), OPENROUTER_API_KEY="k", DEEPSEEK_API_KEY="k")
    create = _capture(orch.client)

    # DeepSeek's own API is skipped even though its key is set.
    for model in (Model.CLAUDE_SONNET_5, Model.DEEPSEEK_V4_FLASH):
        await orch.client.call(model, "hi", max_tokens=10)
        assert create.await_args.kwargs["extra_body"]["provider"] == _DENY


async def test_other_provider_settings_are_kept(make):
    orch = make(_no_training(), OPENROUTER_API_KEY="k")
    create = _capture(orch.client)
    body = {"provider": {"sort": "price", "data_collection": "allow"}, "x": 1}
    await orch.client.call(Model.CLAUDE_SONNET_5, "hi", max_tokens=10, extra_body=body)
    sent = create.await_args.kwargs["extra_body"]
    assert sent["provider"] == {"sort": "price", **_DENY}
    assert sent["x"] == 1


@pytest.mark.parametrize(
    "policies", [[], [_no_training(enforcement_mode=EnforcementMode.MONITOR)]], ids=["none", "mon"]
)
async def test_nothing_changes_without_an_enforced_policy(make, policies):
    orch = make(*policies, OPENROUTER_API_KEY="k")
    create = _capture(orch.client)
    await orch.client.call(Model.CLAUDE_SONNET_5, "hi", max_tokens=10)
    assert "provider" not in (create.await_args.kwargs.get("extra_body") or {})


async def test_a_task_level_policy_covers_that_task_only(make):
    orch = make(node_policies={"t": [_no_training()]}, OPENROUTER_API_KEY="k")
    assert not orch.client.openrouter_body()
    with orch._c.policy_guard.for_task("t"):
        assert orch.client.openrouter_body() == {"provider": _DENY}


async def test_deepseek_key_alone_offers_no_model(make):
    orch = make(_no_training(), DEEPSEEK_API_KEY="k")
    assert not orch.client.is_available(Model.DEEPSEEK_V4_FLASH)
    assert orch._selector.select(TaskType.CODE_GEN) is None


async def test_structured_decomposition_obeys_the_policy(make, monkeypatch):
    orch = make(_no_training(), OPENROUTER_API_KEY="k")
    create = AsyncMock(return_value=SimpleNamespace(to_tasks=list))
    instructor_client = MagicMock()
    instructor_client.chat.completions.create = create
    monkeypatch.setattr(
        "orchestrator.structured_outputs.TaskDecomposer.get_client",
        lambda *_a: instructor_client,
    )
    await decompose_project(
        project="a small API",
        criteria="tests pass",
        model=Model.DEEPSEEK_V4_FLASH,
        client=orch.client,
        decomposer=MagicMock(decompose=AsyncMock(return_value={})),
        api_health={},
        record_failure_fn=MagicMock(),
        charge_fn=AsyncMock(),
    )
    assert create.await_args.kwargs["extra_body"] == {"provider": _DENY}


@pytest.mark.parametrize("path", _FILES, ids=lambda p: p.stem)
async def test_saved_project_files_have_a_model_for_writing_code(make, path):
    policies = load_project_file(path).spec.policy_set.global_policies
    orch = make(*policies, OPENROUTER_API_KEY="k")
    orch._c.policy_guard.require_permitted_model()
    for task_type in (TaskType.CODE_GEN, TaskType.CODE_REVIEW, TaskType.EVALUATE):
        assert orch._selector.select(task_type)
