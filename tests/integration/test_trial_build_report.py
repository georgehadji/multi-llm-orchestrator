"""What the first trial build reported wrongly: scores, status, costs and model names."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.application.evaluator import EvaluatorService
from orchestrator.application.verification_gate import VerificationGate
from orchestrator.budget import Budget, meter_spend
from orchestrator.cache import DiskCache
from orchestrator.domain.billing import billed_cost
from orchestrator.engine import Orchestrator
from orchestrator.engine_core.pipeline import PipelineContext, TaskPipeline
from orchestrator.engine_core.pipeline_executor import PipelineExecutor
from orchestrator.engine_core.stages.evaluate import EvaluateStage
from orchestrator.engine_core.stages.generate import GenerateStage
from orchestrator.engine_core.stages.self_consistency import EnhancedSelfConsistencyStage
from orchestrator.engine_core.stages.validate import ValidateStage
from orchestrator.engine_core.state_coordinator import StateCoordinator
from orchestrator.engine_core.validator import TaskValidator
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.sandboxes import SubprocessSandbox
from orchestrator.infrastructure.state import StateManager
from orchestrator.infrastructure.verification_checks import (
    _make_build_check,
    _make_syntax_check,
    _make_type_check,
)
from orchestrator.models import (
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskResult,
    TaskStatus,
    TaskType,
)
from orchestrator.project_mgmt.assembler import ProjectAssembler
from orchestrator.quality.preflight import PreflightAction, PreflightValidator

pytestmark = pytest.mark.integration

CODE = "```python\ndef add(a, b):\n    return a + b\n```"
LONG_CODE = CODE.replace("return", "total = a + b  # the sum of both numbers\n    return")


def _task(**extra) -> Task:
    return Task(id="t1", type=TaskType.CODE_GEN, prompt="write add()", **extra)


class _Client:
    """Answers each model with its own text, at a fixed cost."""

    def __init__(self, answers: dict, cost: float = 0.01) -> None:
        self.answers, self.cost, self.asked = answers, cost, []

    async def call(self, model, prompt, **_kwargs):
        self.asked.append(model)
        return APIResponse(text=self.answers[model], model=model, cost_usd=self.cost)


def _evaluator(client, budget=None) -> EvaluatorService:
    return EvaluatorService(
        client=client,
        budget=budget or Budget(),
        get_models_fn=lambda _type: list(client.answers),
    )


async def test_the_next_model_scores_when_the_first_gives_no_score():
    client = _Client({Model.GPT_4O: "", Model.GPT_4O_MINI: '{"score": 0.9, "issues": []}'})
    report = await _evaluator(client).evaluate(_task(), CODE)
    assert report.scored and report.score == pytest.approx(0.9)
    assert report.model_used == Model.GPT_4O_MINI.value


async def test_a_missing_score_is_not_averaged_into_a_real_one():
    client = MagicMock()
    client.call = AsyncMock(
        side_effect=[
            APIResponse(text="", model=Model.GPT_4O),
            APIResponse(text='{"score": 0.9}', model=Model.GPT_4O),
        ]
    )
    service = EvaluatorService(client, Budget(), get_models_fn=lambda _type: [Model.GPT_4O])
    assert (await service.evaluate(_task(), CODE)).score == pytest.approx(0.9)


async def test_an_unscored_task_says_so_and_is_not_written_again():
    client = _Client({Model.GPT_4O: "I am still thinking"})
    writer = _Client({Model.GPT_4O_MINI: CODE})
    budget = Budget()
    selector = MagicMock(allows=lambda _m: True, select=lambda _t: Model.GPT_4O_MINI)
    executor = PipelineExecutor(
        pipeline=TaskPipeline(
            [
                GenerateStage(writer, budget, selector),
                EvaluateStage(_evaluator(client, budget)),
                EnhancedSelfConsistencyStage(),
            ]
        ),
        selector=selector,
    )
    result = await executor.execute(_task())
    assert result.status == TaskStatus.DEGRADED
    assert result.metadata["not_scored"]
    assert writer.asked == [Model.GPT_4O_MINI]
    # One answer and two scoring calls, which were missing from the task's cost.
    assert result.cost_usd == pytest.approx(0.03) == pytest.approx(budget.spent_usd)


async def test_tasks_that_run_side_by_side_are_metered_apart():
    budget = Budget()

    async def spend(amount: float) -> float:
        with meter_spend() as meter:
            await budget.charge(amount)
            await asyncio.sleep(0)
            await budget.charge(amount)
        return meter.usd

    assert await asyncio.gather(spend(1.0), spend(0.25)) == [2.0, 0.5]
    assert budget.spent_usd == 2.5


async def test_the_result_names_the_model_that_really_answered():
    client = MagicMock()
    client.call = AsyncMock(return_value=APIResponse(text=CODE, model=Model.QWEN_3_CODER_NEXT))
    selector = MagicMock(allows=lambda _m: True, select=lambda _t: Model.LAGUNA_S_2_1)
    ctx = await GenerateStage(client, Budget(), selector).process(PipelineContext(task=_task()))
    assert ctx.model == Model.QWEN_3_CODER_NEXT


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (SimpleNamespace(cost=0.02), 0.02),
        (SimpleNamespace(cost=0.0), 0.0),
        (SimpleNamespace(prompt_tokens=5), None),
        (None, None),
        (MagicMock(), None),
        (
            SimpleNamespace(cost=0.01, is_byok=True, cost_details={"upstream_inference_cost": 0.2}),
            0.21,
        ),
    ],
)
def test_the_billed_amount_is_read_from_the_answer(usage, expected):
    assert billed_cost(usage) == (None if expected is None else pytest.approx(expected))


def _state(status: TaskStatus) -> ProjectState:
    task = _task()
    result = TaskResult(
        task_id="t1", output=LONG_CODE, score=0.5, model_used=Model.GPT_4O_MINI, status=status
    )
    return ProjectState(
        project_description="Adder",
        success_criteria="adds",
        budget=Budget(),
        tasks={"t1": task},
        results={"t1": result},
        execution_order=["t1"],
    )


@pytest.mark.parametrize(
    ("task_status", "expected"),
    [
        (TaskStatus.COMPLETED, ProjectStatus.SUCCESS),
        (TaskStatus.DEGRADED, ProjectStatus.COMPLETED_DEGRADED),
    ],
)
def test_a_degraded_task_is_not_a_success(task_status, expected):
    assert StateCoordinator().determine_final_status(_state(task_status)) == expected


async def test_the_project_is_assembled_from_inside_a_running_loop(tmp_path):
    created = ProjectAssembler(tmp_path, _state(TaskStatus.COMPLETED)).assemble()
    assert "Dockerfile" in created and (tmp_path / "Dockerfile").exists()


async def test_a_library_that_is_not_installed_here_does_not_fail_the_build_check():
    check = _make_build_check(SubprocessSandbox())
    passed, reason = await check.run("```python\nimport no_such_library_xyz\n```")
    assert passed and "no_such_library_xyz" in reason
    assert not (await check.run("```python\nundefined_name\n```"))[0]


async def test_the_type_check_does_not_use_this_repositorys_strict_settings():
    code = "from a_library_not_here import Base\n\n\nclass Item(Base):\n    name = 'x'\n"
    ok, reason = await _make_type_check().run(code)
    assert ok, reason
    ok, reason = await _make_type_check().run("def f() -> int:\n    return 'x'\n")
    assert not ok and "return-value" in reason


async def test_output_that_fails_the_syntax_gate_is_reported_as_failing_it():
    gate = VerificationGate(checks=[_make_syntax_check()])
    service = EvaluatorService(MagicMock(), Budget(), lambda _t: [], verification_gate=gate)
    ctx = PipelineContext(task=_task(), output="```python\ndef broken(:\n```")
    for stage in (EvaluateStage(service), ValidateStage()):
        ctx = await stage.process(ctx)
    assert not ctx.to_task_result().deterministic_check_passed


async def test_the_project_files_quality_targets_reach_the_tasks(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    orch = Orchestrator(
        budget=Budget(),
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
    )
    orch.client._dispatch = AsyncMock(
        return_value=APIResponse(text=CODE, model=Model.GPT_4O_MINI, cost_usd=0.01)
    )
    tasks = {"t1": _task(acceptance_threshold=0.85)}
    orch._project_runner._generator = SimpleNamespace(
        decompose=AsyncMock(return_value=SimpleNamespace(succeeded=True, tasks=tasks, error=None))
    )
    try:
        state = await orch.run_project("d", "c", quality_targets={TaskType.CODE_GEN: 0.91})
    finally:
        await orch.state_mgr.close()
        await orch.cache.close()
    assert state.tasks["t1"].acceptance_threshold == 0.91


_AUTH_CODE = """
SECRET_KEY = "change-me-in-production"
def test_login(session, client):
    session.exec("SELECT 1")
    body = {"username": "ada", "password": "correct-horse"}
    for n in range(3): assert n < 4 > 2, f"{{{n}}}"
"""


@pytest.mark.parametrize("prompt", ["Write the login tests", "Bewerk het bestand alsjeblieft"])
def test_preflight_lets_ordinary_auth_code_pass(prompt):
    context = {"task_type": "code_generation", "user_request": prompt}
    result = PreflightValidator().validate(_AUTH_CODE, context)
    assert result.action == PreflightAction.PASS, result.reason or result.enrichment


@pytest.mark.parametrize("bad", ["x = eval(text)", "KEY = 'sk-ant-abcdefghijklmnopqrstuvwxyz'"])
def test_preflight_still_blocks_eval_and_real_keys_in_code(bad):
    result = PreflightValidator().validate(_AUTH_CODE + bad, {"task_type": "code_generation"})
    assert result.action == PreflightAction.BLOCK


async def test_a_preflight_revision_sees_what_it_revises():
    client = _Client({Model.GPT_4O: CODE})
    client.call = AsyncMock(return_value=APIResponse(text=CODE, model=Model.GPT_4O))
    validator = TaskValidator(client, Budget(), preflight_validator=PreflightValidator())
    task = _task(context="FILES: app/database.py")
    await validator.run_preflight_check(task, "x = eval(text)  # the old code", 0.9, Model.GPT_4O)
    prompt = client.call.call_args.args[1]
    assert "the old code" in prompt and "app/database.py" in prompt and "write add()" in prompt
