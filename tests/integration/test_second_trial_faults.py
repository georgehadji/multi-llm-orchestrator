"""What the second trial build got wrong: it spent its budget on checks, not on files."""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.application.cli_helpers import _print_results
from orchestrator.application.decomposer_service import decompose_project
from orchestrator.application.evaluator import EvaluatorService
from orchestrator.application.project_finisher import ProjectFinisher
from orchestrator.application.project_layout import share_layout
from orchestrator.application.verification_gate import VerificationGate
from orchestrator.application.write_reserve import WriteReserve
from orchestrator.architecture_rules import ArchitectureAnalyzer, ArchitectureRulesEngine
from orchestrator.budget import Budget
from orchestrator.engine_core.pipeline import PipelineContext
from orchestrator.engine_core.retry_decision import why_no_retry
from orchestrator.engine_core.stages.critique import CritiqueStage
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.verification_checks import default_checks
from orchestrator.models import (
    AttemptRecord,
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskResult,
    TaskStatus,
    TaskType,
)
from orchestrator.output_writer import write_output_dir
from orchestrator.structured_outputs import TaskDecomposer

pytestmark = pytest.mark.integration

TEMPLATE = '"""${message}"""\n\nfrom alembic import op\n${imports if imports else ""}\n'


def _task(path: str = "app/models.py", **kwargs) -> Task:
    defaults = {"id": "t", "type": TaskType.CODE_GEN, "prompt": f"Write {path}"}
    return Task(**{**defaults, "target_path": path, "acceptance_threshold": 0.88, **kwargs})


def _client(*texts: str, cost: float = 0.01):
    answers = [APIResponse(text=t, model=Model.GPT_4O_MINI, cost_usd=cost) for t in texts]
    return MagicMock(call=AsyncMock(side_effect=answers))


def _ctx(score: float, **kwargs) -> PipelineContext:
    return PipelineContext(task=_task(), model=Model.GPT_4O, output="x = 1", score=score, **kwargs)


# ── Fewer calls ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("first", "calls"), [(0.95, 1), (0.5, 1), (0.9, 2), (0.85, 2)])
async def test_only_a_close_score_is_asked_for_twice(first, calls):
    client = _client(f'{{"score": {first}}}', f'{{"score": {first}}}')
    service = EvaluatorService(client, Budget(), lambda _type: [Model.GPT_4O_MINI])
    await service.evaluate(_task(), "x = 1")
    assert client.call.await_count == calls


async def test_the_scorer_knows_the_other_files():
    tasks = {
        "a": _task("app/database.py", id="a", prompt="Define Base"),
        "b": _task("app/models.py", id="b", prompt="Define Item"),
    }
    share_layout(tasks)
    client = _client('{"score": 1.0}')
    service = EvaluatorService(client, Budget(), lambda _type: [Model.GPT_4O_MINI])
    await service.evaluate(tasks["b"], "from app.database import Base")
    assert "app/database.py: Define Base" in client.call.await_args.args[1]


async def test_a_score_that_could_pass_the_cap_is_not_asked_for():
    client = _client('{"score": 1.0}')
    budget = Budget(max_usd=0.0001)
    service = EvaluatorService(client, budget, lambda _type: [Model.GPT_6_2_SOL])
    report = await service.evaluate(_task(), "x = 1")
    assert not report.scored and not client.call.await_count and budget.spent_usd == 0


@pytest.mark.parametrize(("score", "calls"), [(0.9, 0), (0.6, 1)])
async def test_only_an_answer_that_is_written_again_is_reviewed(score, calls):
    client = _client("Rename it.")
    stage = CritiqueStage(client, get_reviewer_fn=lambda *_a: Model.GPT_4O_MINI)
    ctx = await stage.process(_ctx(score, critique="Issue from the scorer"))
    assert client.call.await_count == calls
    assert "Issue from the scorer" in ctx.critique


def test_a_retry_that_did_not_help_is_the_last():
    first = AttemptRecord(0, "m", "x = 1", "low score", score=0.8)
    assert "no better" in why_no_retry(_ctx(0.8, attempt=1, attempt_history=[first]))
    assert why_no_retry(_ctx(0.85, attempt=1, attempt_history=[first])) == ""
    # A failed check is another matter: the retry is told what to mend.
    failed = _ctx(0.15, attempt=1, attempt_history=[first], deterministic_check_passed=False)
    assert why_no_retry(failed) == ""


# ── Every file before any polish ──────────────────────────────────────────────


async def test_no_retry_while_the_budget_is_needed_for_unwritten_files():
    budget = Budget(max_usd=1.0)
    reserve = WriteReserve(budget)
    reserve.plan(["a", "b", "c", "d"])
    await budget.charge(0.1)
    reserve.wrote("a", 0.1, 0.2)
    assert reserve.allows_extra()  # 0.90 left, 0.575 needed
    await budget.charge(0.4)
    assert not reserve.allows_extra()
    assert "not written yet" in why_no_retry(_ctx(0.5), write_reserve=reserve)
    for tid in "bcd":
        reserve.drop(tid)
    assert reserve.allows_extra()


def test_tool_files_are_written_after_the_server():
    paths = ["app/main.py", "app/models.py", "alembic.ini", "migrations/env.py", "tests/test_a.py"]
    tasks = {p: _task(p, id=p) for p in paths}
    share_layout(tasks)
    assert tasks["app/main.py"].dependencies == ["app/models.py"]
    for late in paths[2:]:
        assert "app/main.py" in tasks[late].dependencies


# ── Templates ─────────────────────────────────────────────────────────────────


async def test_a_template_is_not_checked_as_python():
    gate = VerificationGate(default_checks())
    assert not (await gate.run(TEMPLATE)).passed
    assert (await gate.run(TEMPLATE, target_path="migrations/script.py.mako")).passed
    assert not (await gate.run("def f(:\n", target_path="app/models.py")).passed


# ── Costs ─────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("valid", [True, False])
async def test_planning_costs_what_it_was_billed(monkeypatch, valid):
    """Also when the answer is no valid plan: it is paid for."""
    import instructor
    import openai

    plan = {
        "tasks": [{"id": "task_001", "type": "code_generation", "prompt": "Write the models."}],
        "execution_order": ["task_001"],
    }

    def completion(text: str, cost: float):
        return openai.types.chat.ChatCompletion.model_validate(
            {
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 5,
                    "total_tokens": 10,
                    "cost": cost,
                },
            }
        )

    api = openai.AsyncOpenAI(api_key="not-real")
    monkeypatch.setattr(
        api.chat.completions,
        "create",
        AsyncMock(return_value=completion(json.dumps(plan) if valid else "{}", 0.23)),
    )
    client = instructor.from_openai(api, mode=instructor.Mode.JSON)
    monkeypatch.setattr(TaskDecomposer, "get_client", lambda *_a: client)
    budget = Budget()
    tasks = await decompose_project(
        project="An API",
        criteria="works",
        model=Model.GPT_4O_MINI,
        client=MagicMock(has_openrouter_key=True, openrouter_body=dict),
        decomposer=MagicMock(decompose=AsyncMock(return_value={})),
        api_health={},
        record_failure_fn=AsyncMock(),
        charge_fn=lambda amount: budget.charge(amount, "decomposition"),
    )
    assert list(tasks) == (["task_001"] if valid else [])
    assert budget.spent_usd == pytest.approx(0.23)


# ── Architecture ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("text", "kind", "databases"),
    [
        ("REST API with SQLite and interactive documentation in JSON", "relational", ["sqlite"]),
        ("A REST API with FastAPI, documented", "relational", ["postgresql"]),
        ("A FastAPI service on MongoDB", "document", ["mongodb"]),
        ("A FastAPI service, no database", "none", []),
    ],
)
def test_the_rules_take_the_database_that_is_asked_for(text, kind, databases):
    decision = ArchitectureAnalyzer().analyze(text, "")
    assert decision.database_type.value == kind
    assert decision.stack.databases == databases


async def test_the_paid_architecture_answers_are_used():
    client = MagicMock()
    answer = {
        "style": "layered",
        "paradigm": "object_oriented",
        "api_style": "rest",
        "database_type": "relational",
        "primary_language": "python",
        "databases": ["sqlite"],
    }
    review = {"can_optimize": True, "changes": [], "optimized_architecture": answer}
    client.call = AsyncMock(
        side_effect=[APIResponse(json.dumps(a), Model.GPT_4O) for a in (answer, review)]
    )
    engine = ArchitectureRulesEngine(client=client)
    rules = await engine._generate_rules_with_llm("An API with SQLite", "works", "")
    assert rules is not None and rules._llm_generated
    better = await engine._optimize_rules_with_llm(rules, "An API with SQLite", "works")
    assert better is not None and better.architecture.stack.databases == ["sqlite"]


# ── What the user is told ─────────────────────────────────────────────────────


async def test_the_report_says_that_the_budget_ran_out(tmp_path, capsys):
    tasks = {p: _task(p, id=p) for p in ("app/models.py", "app/main.py")}
    share_layout(tasks)
    written = "from fastapi import APIRouter\n\nrouter = APIRouter()\n"
    results = {
        "app/models.py": TaskResult(
            "app/models.py", written, 0.9, Model.GPT_4O, status=TaskStatus.COMPLETED, cost_usd=2.5
        ),
        "app/main.py": TaskResult(
            "app/main.py",
            "",
            0.0,
            Model.GPT_4O,
            status=TaskStatus.FAILED,
            metadata={"stop_reason": "budget_exhausted"},
        ),
    }
    budget = Budget(max_usd=3.0, spent_usd=2.99)
    state = ProjectState(
        project_description="Items API",
        success_criteria="works",
        budget=budget,
        tasks=tasks,
        results=results,
        execution_order=list(tasks),
        status=ProjectStatus.PARTIAL_SUCCESS,
    )
    failed = AsyncMock(return_value=results["app/main.py"])
    report = await ProjectFinisher(failed, budget, SimpleNamespace()).finish(state)
    lines = "\n".join(report.lines())
    assert "budget of $3.00 ran out" in lines and "app/main.py" in lines
    assert "Docker" not in lines and "missing" in lines

    out = write_output_dir(state, str(tmp_path / "out"), project_id="p", delivery=report)
    readme = (out / "README.md").read_text()
    assert "not finished" in readme and "no start command" in readme and "ran out" in readme
    summary = json.loads((out / "summary.json").read_text())
    done, missing = summary["tasks"]
    assert (done["scored"], done["deterministic_check_passed"]) == (True, True)
    assert (missing["scored"], missing["deterministic_check_passed"]) == (False, None)
    assert missing["stop_reason"] == "budget_exhausted"
    assert summary["totals"]["total_cost_usd"] == 2.99

    _print_results(state)
    printed = capsys.readouterr().out
    assert "the budget ran out" in printed and "1 of 2 tasks failed" in printed
