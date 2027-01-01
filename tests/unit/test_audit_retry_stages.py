"""Regression tests: details of the stage and retry fixes (DA-07, DA-09, DA-25)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.domain.verification import DeterministicResult
from orchestrator.engine_core.pipeline import PipelineContext
from orchestrator.engine_core.pipeline_executor import PipelineExecutor
from orchestrator.engine_core.stages.preflight import PreflightStage
from orchestrator.engine_core.stages.validate import ValidateStage
from orchestrator.engine_core.validator import TaskValidator
from orchestrator.models import Model, Task, TaskStatus, TaskType
from orchestrator.operations.feedback import CritiqueReport
from orchestrator.preflight import PreflightAction, PreflightResult
from orchestrator.quality import validators

pytestmark = pytest.mark.unit


def _task(**kwargs) -> Task:
    return Task(**{"id": "t", "type": TaskType.REASONING, "prompt": "return json", **kwargs})


def _validator(text: str, *actions: PreflightAction) -> TaskValidator:
    results = iter(PreflightResult(action=a, passed=a == PreflightAction.PASS) for a in actions)
    return TaskValidator(
        client=SimpleNamespace(
            call=AsyncMock(return_value=SimpleNamespace(text=text, cost_usd=0.01))
        ),
        budget=SimpleNamespace(charge=AsyncMock()),
        preflight_validator=SimpleNamespace(validate=lambda **_: next(results)),
    )


@pytest.mark.parametrize("revised", ["", "  \n"])
@pytest.mark.parametrize(
    "action, score", [(PreflightAction.ENRICH, 0.9), (PreflightAction.BLOCK, 0.0)]
)
async def test_empty_preflight_revision_keeps_the_original(revised, action, score):
    validator = _validator(revised, action, PreflightAction.PASS)

    output, new_score, _ = await validator.run_preflight_check(
        _task(), "the original", 0.9, Model.GPT_4O_MINI
    )

    assert (output, new_score) == ("the original", score)


async def test_preflight_revision_is_checked_by_the_hard_validators():
    ctx = PipelineContext(
        task=_task(hard_validators=["json_schema"]),
        output='{"ok": true}',
        score=0.9,
        model=Model.GPT_4O_MINI,
    )
    validator = _validator("Sure, here it is", PreflightAction.ENRICH, PreflightAction.PASS)

    ctx = await PreflightStage(validator=validator).process(ctx)

    assert ctx.deterministic_check_passed is False
    assert ctx.score <= 0.15


async def test_low_threshold_does_not_accept_a_vetoed_output():
    async def run(ctx):
        ctx.output = "not json"
        return await ValidateStage().process(ctx)

    executor = PipelineExecutor(
        pipeline=SimpleNamespace(run=run), selector=MagicMock(), background_tasks=set()
    )

    result = await executor.execute(
        _task(hard_validators=["json_schema"], acceptance_threshold=0.0)
    )

    assert result.status == TaskStatus.DEGRADED


async def test_python_validators_do_not_veto_another_language():
    ctx = PipelineContext(
        task=_task(prompt="write a React component", hard_validators=["python_syntax", "ruff"]),
        output="export default function App() { return <p>hi</p>; }",
        score=0.9,
    )

    ctx = await ValidateStage().process(ctx)

    assert (ctx.score, ctx.deterministic_check_passed) == (0.9, True)


@pytest.mark.parametrize("fence", ["```json", "```", "```JSON"])
def test_fenced_json_is_valid_json(fence):
    assert validators.validate_json_schema(f'{fence}\n{{"a": "```"}}\n```').passed


@pytest.mark.parametrize("text", ["```json\n{bad}\n```", 'Here:\n```json\n{"a": 1}\n```', ""])
def test_other_text_is_not_valid_json(text):
    assert not validators.validate_json_schema(text).passed


LONG = "import os\n" + "\n".join(f"x{i} = {i}" for i in range(60))


@pytest.mark.parametrize(
    "code",
    [
        f"{LONG}\ndef total():\n    return x1",
        f"{LONG}\n# see also:",
        "    @property\n    def total(self):\n        y = 1\n"
        + "        y += 1\n" * 60
        + "        return y",
        "```py\nx = 1\n```",
        "```Python\nx = 1\n```",
        "```python3\nimport os\n```",
    ],
)
def test_complete_python_passes_the_syntax_validator(code):
    assert validators.validate_python_syntax(code).passed


@pytest.mark.parametrize("code", [f"{LONG}\ndef total():", f"{LONG}\nreturn total of"])
def test_cut_off_python_is_reported_as_truncated(code):
    result = validators.validate_python_syntax(code)

    assert not result.passed
    assert "truncated" in result.details


def test_pytest_validator_is_skipped_without_pytest(monkeypatch):
    import importlib.util

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name, *a: None if name == "pytest" else find_spec(name)
    )
    monkeypatch.setattr(validators.subprocess, "run", MagicMock(side_effect=AssertionError))

    assert validators.validate_pytest("x = 1").passed


def test_advice_from_automatic_checks_is_in_the_critique():
    report = CritiqueReport(
        task_id="t",
        deterministic=DeterministicResult(failure_summary={"lint": "F821 undefined name"}),
    )

    text = report.to_prompt_context()

    assert "lint: F821 undefined name" in text
    assert "checks" not in CritiqueReport(task_id="t").to_prompt_context()
