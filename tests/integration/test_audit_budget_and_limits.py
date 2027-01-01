"""Regression tests for audit findings DA-05, DA-27 and DA-45: money and limits are real."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from orchestrator.budget import Budget
from orchestrator.domain.exceptions import BudgetExceededError
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import (
    Model,
    Task,
    TaskResult,
    TaskStatus,
    TaskType,
    estimate_cost,
)

pytestmark = pytest.mark.integration

CODE = "def add(a: int, b: int) -> int:\n    return a + b\n"


async def _no_call(*_a, **_k):
    raise RuntimeError("this test makes no LLM call")


@pytest.fixture
async def make(tmp_path, monkeypatch):
    """Factory for a real Orchestrator whose LLM client is a function."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    made = []

    def _make(call=None, tasks=None, **kwargs) -> Orchestrator:
        n = len(made)
        kwargs.setdefault("budget", Budget(max_usd=5))
        orch = Orchestrator(
            cache=DiskCache(tmp_path / f"c{n}.db"),
            state_manager=StateManager(tmp_path / f"s{n}.db"),
            **kwargs,
        )
        orch.client.call = call or _no_call
        if tasks is not None:

            async def decompose(*_a, **_k):
                return SimpleNamespace(succeeded=True, tasks=tasks, error=None)

            orch._project_runner._generator = SimpleNamespace(decompose=decompose)
        made.append(orch)
        return orch

    yield _make
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


def _task(task_id: str = "t", **kwargs) -> Task:
    kwargs.setdefault("type", TaskType.REASONING)
    kwargs.setdefault("prompt", "explain addition")
    return Task(id=task_id, **kwargs)


def _result(task: Task) -> TaskResult:
    return TaskResult(task.id, "ok", 0.95, Model.GPT_4O_MINI, status=TaskStatus.COMPLETED)


def _is_judge(system: str | None) -> bool:
    return "Adversarial code reviewer" in (system or "")


def _is_verifier(system: str | None) -> bool:
    return "claim extraction expert" in (system or "")


# ── DA-05: the verifier's calls are paid calls ───────────────────────────────


async def test_every_paid_call_is_charged_to_the_budget(make):
    paid: list = []

    async def call(model=None, prompt="", system="", **_k):
        paid.append(system)
        text = '{"score": 0.95, "issues": []}' if _is_judge(system) else CODE
        return APIResponse(text, model, 1, 1, 0.01)

    orch = make(call)

    await orch._execute_task(_task(type=TaskType.CODE_GEN, prompt="write add"))

    assert any(_is_verifier(s) for s in paid)
    assert orch.budget.spent_usd == pytest.approx(0.01 * len(paid))


async def test_parallel_verifier_calls_cannot_overshoot_the_cap_together():
    from orchestrator.application.budgeted_client import BudgetedClient

    sent: list = []

    class Client:
        async def call(self, model, prompt, **_k):
            sent.append(model)
            await asyncio.sleep(0)
            return APIResponse("ok", model, 1, 1, 0.0)

    model = Model.GPT_4O_MINI
    budget = Budget(max_usd=estimate_cost(model, 1, 1000) * 1.5)
    client = BudgetedClient(Client(), budget, "evaluation")

    results = await asyncio.gather(
        *(client.call(model, "four", max_tokens=1000) for _ in range(3)), return_exceptions=True
    )

    assert len(sent) == 1
    assert [type(r) for r in results[1:]] == [BudgetExceededError] * 2


@pytest.mark.parametrize("error", [RuntimeError, asyncio.CancelledError])
async def test_failed_or_cancelled_verifier_call_gives_its_reservation_back(error):
    from orchestrator.application.budgeted_client import BudgetedClient

    class Client:
        async def call(self, *_a, **_k):
            raise error

    budget = Budget(max_usd=1.0)
    with pytest.raises(error):
        await BudgetedClient(Client(), budget, "evaluation").call(Model.GPT_4O_MINI, "p")

    assert await budget.reserve(1.0)


async def test_verifier_without_budget_does_not_fail_a_good_task(make):
    """Running out of money for the check is not evidence against the code."""
    orch = make()
    sent: list = []

    async def call(model=None, prompt="", system="", **_k):
        sent.append(system)
        if _is_judge(system):
            # Leave enough for the verifier's cheap fallback, not for its first call.
            left = estimate_cost(model, 200, 1500)
            orch.budget.spent_usd = orch.budget.max_usd - left
            return APIResponse('{"score": 0.95, "issues": []}', model, 1, 1, 0.0)
        return APIResponse(CODE, model, 1, 1, 0.0)

    orch.client.call = call

    result = await orch._execute_task(_task(type=TaskType.CODE_GEN, prompt="write add"))

    assert not any(_is_verifier(s) for s in sent)
    assert not any("expert AI assistant" in (s or "") for s in sent)
    assert result.status == TaskStatus.COMPLETED
