"""Decomposed tasks get a token limit that suits their type, within the budget."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from orchestrator.application.decomposer import Decomposer
from orchestrator.budget import Budget
from orchestrator.engine_core.pipeline import PipelineContext
from orchestrator.engine_core.pipeline_executor import PipelineExecutor
from orchestrator.engine_core.stages.critique import CritiqueStage
from orchestrator.engine_core.stages.generate import GenerateStage
from orchestrator.models import Model, Task, TaskStatus, TaskType, estimate_cost
from orchestrator.output_writer import extract_named_files
from orchestrator.structured_outputs import TaskInput

pytestmark = pytest.mark.unit
MODEL = Model.GPT_4O  # does not think, so a call costs at most its answer


def _parse_whole(item):
    return Decomposer.__new__(Decomposer)._parse_decomposition(json.dumps([item]))["task_001"]


def _parse_cut_off(item):
    return Decomposer.__new__(Decomposer)._repair_partial_tasks([item])["task_001"]


def _parse_structured(item):
    return TaskInput(**item).to_task()


@pytest.mark.parametrize("parse", [_parse_whole, _parse_cut_off, _parse_structured])
@pytest.mark.parametrize(
    "task_type, limit",
    [
        ("code_generation", 8192),
        ("code_review", 4096),
        ("complex_reasoning", 4096),
        ("creative_writing", 4096),
        ("data_extraction", 2048),
        ("evaluation", 2048),
    ],
)
def test_token_limit_follows_the_task_type(parse, task_type, limit):
    task = parse({"id": "task_001", "type": task_type, "prompt": "do it"})

    assert task.max_output_tokens == limit


def test_no_task_gets_less_than_the_old_limit():
    task = _parse_whole({"id": "task_001", "type": "summarization", "prompt": "do it"})

    assert task.max_output_tokens == 1500


def _stage(budget, asked, error=None):
    async def call(**kwargs):
        asked.append(kwargs["max_tokens"])
        await asyncio.sleep(0.01)
        if error:
            raise error
        return SimpleNamespace(
            text="x = 1", cost_usd=0.01, input_tokens=1, output_tokens=1, model=None
        )

    selector = MagicMock()
    selector.allows.return_value = True
    selector.is_healthy.return_value = False
    return GenerateStage(client=SimpleNamespace(call=call), budget=budget, selector=selector)


def _ctx():
    task = Task(id="t", type=TaskType.CODE_GEN, prompt="do it", max_output_tokens=8192)
    task.preferred_model = MODEL
    return PipelineContext(task=task)


@pytest.mark.parametrize("error", [None, RuntimeError("down")])
async def test_parallel_tasks_wait_for_held_budget_instead_of_failing(error):
    budget = Budget(max_usd=0.15)  # room for one full-length call at a time
    asked = []
    stage = _stage(budget, asked, error)

    done = await asyncio.wait_for(
        asyncio.gather(*(stage.process(_ctx()) for _ in range(3))), timeout=5
    )

    expected = "provider_error" if error else ""
    assert [ctx.abort_reason for ctx in done] == [expected] * 3
    assert set(asked) == {8192}
    assert budget.remaining_usd == pytest.approx(0.15 if error else 0.12)


async def test_call_is_shortened_to_what_the_budget_can_pay():
    asked = []
    budget = Budget(max_usd=estimate_cost(MODEL, 1000, 4096))

    ctx = await _stage(budget, asked).process(_ctx())

    assert (asked, ctx.abort_reason) == ([4096], "")


async def test_call_is_not_shortened_below_the_old_limit():
    asked = []
    budget = Budget(max_usd=estimate_cost(MODEL, 0, 1000))

    ctx = await _stage(budget, asked).process(_ctx())

    assert (asked, ctx.abort_reason) == ([], "budget_exhausted")


@pytest.mark.parametrize(
    "first_output, status", [("x = 1", TaskStatus.DEGRADED), ("", TaskStatus.FAILED)]
)
async def test_retry_that_cannot_be_paid_keeps_the_earlier_answer(first_output, status):
    runs = 0

    async def run(ctx):
        nonlocal runs
        runs += 1
        ctx.should_abort = True
        if runs == 1:
            ctx.set_new_output(first_output)
            ctx.score = 0.5
            ctx.abort_reason = "retry_for_quality"
        else:
            ctx.abort_reason = "budget_exhausted"
        return ctx

    executor = PipelineExecutor(
        pipeline=SimpleNamespace(run=run), selector=MagicMock(), background_tasks=set()
    )
    result = await executor.execute(_ctx().task)

    assert (result.status, result.output) == (status, first_output)
    assert result.metadata["stop_reason"] == "budget_exhausted"


def test_long_file_in_a_multi_file_answer_is_written():
    long_file = "x = 1\n" * 2000
    answer = f"**app/main.py**\n```python\nprint('hello world')\n```\n**app/lib.py**\n```python\n{long_file}```"

    assert extract_named_files(answer)["app/lib.py"] == long_file


def test_distant_code_block_is_not_taken_for_the_named_file():
    assert (
        extract_named_files("**app/lib.py**\n" + "text " * 800 + "\n```\n" + "x = 1\n" * 9 + "```")
        == {}
    )


async def test_reviewer_is_told_that_the_code_was_cut():
    stage = CritiqueStage.__new__(CritiqueStage)
    stage._lsp_validator = None
    ctx = _ctx()

    ctx.output = "x" * 4100
    assert "100 more characters" in await stage._build_critique_prompt(ctx)
    ctx.output = "x" * 4000
    assert "more characters" not in await stage._build_critique_prompt(ctx)
