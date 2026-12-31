"""Regression tests: model health (DA-26) is obeyed."""

from __future__ import annotations

import argparse
from types import SimpleNamespace

import pytest

from orchestrator.budget import Budget
from orchestrator.engine import Orchestrator
from orchestrator.engine_core.container import ServiceContainer
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import (
    FALLBACK_CHAIN,
    Model,
    ProjectStatus,
    Task,
    TaskStatus,
    TaskType,
    get_provider,
)
from orchestrator.policy import JobSpec, Policy, PolicySet
from orchestrator.policy_engine import PolicyViolationError

pytestmark = pytest.mark.integration


@pytest.fixture
async def make(tmp_path, monkeypatch):
    """Factory for a real Orchestrator. ``sent`` lists the models really called."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    made = []

    def _make(tasks=None):
        n = len(made)
        orch = Orchestrator(
            budget=Budget(max_usd=5),
            cache=DiskCache(tmp_path / f"c{n}.db"),
            state_manager=StateManager(tmp_path / f"s{n}.db"),
        )
        sent = []

        async def dispatch(*, model_id, messages, **_k):
            model = Model(model_id)
            sent.append((model, messages[-1]["content"]))
            judge = "Adversarial code reviewer" in messages[0]["content"]
            text = '{"score": 0.95, "issues": []}' if judge else "a good answer"
            return APIResponse(text, model, 1, 1, 0.01)

        # Below UnifiedClient.call, so the client's own policy check still runs.
        orch.client._dispatch = dispatch
        if tasks is not None:

            async def decompose(*_a, **_k):
                return SimpleNamespace(succeeded=True, tasks=tasks, error=None)

            orch._project_runner._generator = SimpleNamespace(decompose=decompose)
        made.append(orch)
        return orch, sent

    yield _make
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


def _task(task_id: str = "t", **kwargs) -> Task:
    return Task(id=task_id, type=TaskType.REASONING, prompt=f"explain {task_id}", **kwargs)


def _block(*providers: str) -> Policy:
    return Policy(name="p", blocked_providers=list(providers))


def _spec(policy_set: PolicySet) -> JobSpec:
    return JobSpec(
        project_description="d",
        success_criteria="c",
        budget=Budget(max_usd=5),
        policy_set=policy_set,
    )


def _top_provider(orch) -> str:
    return get_provider(orch._selector.select(TaskType.REASONING))


async def test_repeatedly_failing_model_is_no_longer_selected(make):
    orch, _sent = make()
    model = orch._selector.select(TaskType.CODE_GEN)

    for _ in range(5):
        await orch._record_failure(model, Exception("401 invalid_authentication"))

    assert orch._selector.select(TaskType.CODE_GEN) != model
