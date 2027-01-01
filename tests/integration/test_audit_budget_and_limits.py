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
    ProjectStatus,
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


async def test_planning_calls_are_charged_to_the_budget(make):
    """Architecture rules, and decomposition answers that could not be parsed."""
    paid: list = []

    async def call(model=None, prompt="", system="", **_k):
        paid.append(system)
        return APIResponse("not json", model, 1, 1, 0.01)

    orch = make(call)

    await orch._architect.generate_rules("an add function", "it adds")
    rules_calls = len(paid)
    assert rules_calls
    assert orch.budget.spent_usd == pytest.approx(0.01 * rules_calls)

    await orch._decomposer.decompose(
        project="an add function",
        criteria="it adds",
        api_health={},
        charge_fn=lambda cost: orch.budget.charge(cost, "decomposition"),
    )
    assert len(paid) > rules_calls
    assert orch.budget.spent_usd == pytest.approx(0.01 * len(paid))


# ── DA-27: the time limit stops new tasks ────────────────────────────────────


async def test_no_task_starts_after_the_time_limit(make):
    """Tasks left unstarted stay out of the results, so the run can be resumed."""
    tasks = {"a": _task("a"), "b": _task("b", dependencies=["a"])}
    orch = make(tasks=tasks, budget=Budget(max_usd=5, max_time_seconds=300))
    started: list = []

    async def execute(task, policy=None):
        started.append(task.id)
        orch.budget.original_start_time -= 400
        return _result(task)

    orch._execute_task = execute

    state = await orch.run_project_with_tasks("d", "c", tasks, project_id="p")

    assert started == ["a"]
    assert list(state.results) == ["a"]
    assert state.status == ProjectStatus.TIMEOUT


async def test_resume_starts_no_task_after_the_time_limit(make):
    from orchestrator.application.resumption_service import ResumptionService
    from orchestrator.models import ProjectState

    used_up = Budget(max_usd=5, max_time_seconds=300)
    used_up.original_start_time -= 400
    tasks = {"a": _task("a"), "b": _task("b")}
    saved = ProjectState("d", "c", used_up, tasks, {}, {}, ProjectStatus.TIMEOUT, ["a", "b"])
    started: list = []

    async def execute(task, policy=None):
        started.append(task.id)
        return _result(task)

    def resume(limit: float):
        live = Budget(max_usd=5, max_time_seconds=limit)
        return ResumptionService(live, {}, execute, make()._determine_final_status).resume(saved)

    assert (await resume(300)).status == ProjectStatus.TIMEOUT
    assert started == []

    assert (await resume(3000)).status == ProjectStatus.SUCCESS
    assert started == ["a", "b"]


async def test_idle_time_before_a_run_does_not_use_up_its_time_limit(make):
    """A server keeps one engine alive far longer than one run may take."""
    tasks = {"t": _task()}
    orch = make(tasks=tasks, budget=Budget(max_usd=5, max_time_seconds=300))
    orch.budget.original_start_time -= 400

    async def execute(task, policy=None):
        return _result(task)

    orch._execute_task = execute

    state = await orch.run_project_with_tasks("d", "c", tasks)

    assert list(state.results) == ["t"]
    assert state.status == ProjectStatus.SUCCESS


# ── DA-45: a job's parallel limit is a limit ─────────────────────────────────


async def test_max_parallel_tasks_is_a_limit(make):
    from orchestrator.policy import JobSpec

    tasks = {f"t{i}": _task(f"t{i}") for i in range(4)}
    orch = make(tasks=tasks, max_parallel_tasks=2)
    live = {"now": 0, "max": 0}

    async def execute(task, policy=None):
        live["now"] += 1
        live["max"] = max(live["max"], live["now"])
        await asyncio.sleep(0.02)
        live["now"] -= 1
        return _result(task)

    orch._execute_task = execute

    await orch.run_job(
        JobSpec(
            project_description="d",
            success_criteria="c",
            budget=Budget(max_usd=5),
            max_parallel_tasks=1,
        )
    )
    assert live["max"] == 1

    # The job's limit ends with the job.
    live["max"] = 0
    await orch.run_project("another project", "c")
    assert live["max"] == 2
