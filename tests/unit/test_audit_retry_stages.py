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
        output="not json",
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
@pytest.mark.parametrize("end", ["\n", "\r\n", ""])
def test_fenced_json_is_valid_json(fence, end):
    assert validators.validate_json_schema(f'{fence}{end or chr(10)}{{"a": "```"}}{end}```').passed


@pytest.mark.parametrize(
    "text", ["```json\n{bad}\n```", 'Here: {"a": 1}', "Here:\n```json\n{bad}\n```", ""]
)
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
        "```python\n/** Author: Someone */\nx = 1\n```",
        "/** Author: Someone */\nx = 1",
        '"""Example:\n\nfrom helpers import add\nadd(1, 2)\n"""\n\nx = 1\n',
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


@pytest.mark.parametrize(
    "code",
    [
        "from .models import User",
        "import os\nKEY = os.environ['AUDIT_TEST_UNSET_KEY']",
        "import xml.not_a_real_module",
    ],
)
def test_code_that_needs_its_project_passes_the_import_check(code):
    assert validators.validate_pytest(code).passed


def test_code_that_fails_on_import_does_not_pass():
    assert not validators.validate_pytest("x = 1 / 0").passed


def test_ruff_does_not_veto_style():
    code = (
        "def f(text):\n    try:\n        return [l for l in text]\n    except:\n        return 0\n"
    )

    assert validators.validate_ruff(code).passed
    assert not validators.validate_ruff("def f():\n    return undefined_name\n").passed


async def test_a_validator_that_crashes_does_not_veto(monkeypatch):
    monkeypatch.setitem(validators.VALIDATORS, "length", MagicMock(side_effect=OSError("no disk")))

    sync = validators.run_validators("text", ["length"])
    offloaded = await validators.async_run_validators("text", ["length"])

    assert [r.passed for r in sync + offloaded] == [True, True]


@pytest.mark.parametrize(
    "task, output, kept",
    [
        ({"prompt": "a FastAPI app that returns HTML"}, "```python\ndef f(:\n```", True),
        ({"prompt": "a Python reactive stream"}, "def f(:", True),
        ({"prompt": "return HTML", "target_language": "python"}, "x", True),
        ({"prompt": "return HTML", "target_path": "app.py"}, "x", True),
        ({"prompt": "a Python service", "target_path": "backend/"}, "x = 1", True),
        ({"prompt": "package the Python app", "target_path": "Dockerfile"}, "FROM x", False),
        ({"prompt": "configure the Python app", "target_path": "ci.yml"}, "on: push", False),
    ],
)
def test_python_validators_run_on_python_only(task, output, kept):
    names = validators.filter_validators_for_task(
        _task(hard_validators=["python_syntax"], **task), output
    )

    assert names == (["python_syntax"] if kept else [])


async def _preflight(original, revised, *actions):
    """Validate *original* (score 0.9), then run the preflight stage on it."""
    ctx = PipelineContext(
        task=_task(hard_validators=["json_schema"]),
        output=original,
        score=0.9,
        critique="fine",
        model=Model.GPT_4O_MINI,
    )
    ctx = await ValidateStage().process(ctx)
    return await PreflightStage(validator=_validator(revised, *actions)).process(ctx)


async def test_valid_output_is_not_replaced_by_a_revision_that_is_not():
    ctx = await _preflight("{}", "What would you like me to revise?", PreflightAction.ENRICH)

    assert (ctx.output, ctx.score, ctx.deterministic_check_passed) == ("{}", 0.9, True)


async def test_valid_revision_drops_the_veto_of_the_original():
    ctx = await _preflight("not json", "{}", PreflightAction.ENRICH, PreflightAction.PASS)

    assert (ctx.output, ctx.score, ctx.critique) == ("{}", 0.9, "fine")
    assert ctx.deterministic_check_passed


async def test_rejected_output_stays_rejected_without_a_revision():
    ctx = await _preflight("not json", "", PreflightAction.ENRICH)

    assert (ctx.output, ctx.score, ctx.deterministic_check_passed) == ("not json", 0.15, False)


def _attempt(ctx, output, score, passed=True, model=Model.GPT_4O):
    ctx.output, ctx.score, ctx.model = output, score, model
    ctx.deterministic_check_passed = passed
    ctx.abort_reason = "retry_for_quality"
    return ctx


async def _execute(*attempts):
    steps = iter(attempts)

    async def run(ctx):
        step = next(steps)
        ctx = step(ctx)
        if step is attempts[-1]:
            ctx.abort_reason = ""
        return ctx

    executor = PipelineExecutor(
        pipeline=SimpleNamespace(run=run), selector=MagicMock(), background_tasks=set()
    )
    return await executor.execute(_task())


async def test_rejected_output_does_not_beat_a_valid_one():
    result = await _execute(
        lambda ctx: _attempt(ctx, "not json", 0.15, passed=False),
        lambda ctx: _attempt(ctx, "{}", 0.0),
    )

    assert result.output == "{}"


async def test_retry_that_could_not_run_does_not_change_the_reported_model():
    result = await _execute(
        lambda ctx: _attempt(ctx, "answer", 0.5),
        lambda ctx: _attempt(ctx, "answer", 0.5, model=Model.GPT_4O_MINI),
    )

    assert result.model_used == Model.GPT_4O


def test_advice_from_automatic_checks_is_in_the_critique():
    report = CritiqueReport(
        task_id="t",
        deterministic=DeterministicResult(failure_summary={"lint": "F821 undefined name"}),
    )

    text = report.to_prompt_context()

    assert "lint: F821 undefined name" in text
    assert "checks" not in CritiqueReport(task_id="t").to_prompt_context()
