"""Decomposed tasks get a token limit that suits their type."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from orchestrator.application.decomposer import Decomposer
from orchestrator.engine_core.stages.generate import GenerateStage
from orchestrator.engine_core.validator import TaskValidator
from orchestrator.models import Model, Task, TaskType
from orchestrator.preflight import PreflightAction, PreflightResult
from orchestrator.structured_outputs import TaskInput

pytestmark = pytest.mark.unit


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


@pytest.mark.parametrize(
    "model, wanted, asked",
    [
        (Model.GPT_4O_MINI, 8192, 4096),
        (Model.GPT_4O_MINI, 1000, 1000),
        (Model.DEEPSEEK_V4_FLASH, 8192, 8192),
    ],
)
async def test_calls_stay_within_the_output_limit_of_the_model(model, wanted, asked):
    client = SimpleNamespace(call=AsyncMock(return_value=SimpleNamespace(text="x", cost_usd=0)))
    task = Task(id="t", type=TaskType.CODE_GEN, prompt="do it", max_output_tokens=wanted)

    stage = GenerateStage.__new__(GenerateStage)
    stage._client = client
    await stage._call(model, "prompt", "system", task)

    revise = PreflightResult(action=PreflightAction.ENRICH, passed=False)
    validator = TaskValidator(
        client=client,
        budget=SimpleNamespace(charge=AsyncMock()),
        preflight_validator=SimpleNamespace(validate=lambda **_: revise),
    )
    await validator.run_preflight_check(task, "answer", 0.9, model)

    assert [c.kwargs["max_tokens"] for c in client.call.await_args_list] == [asked, asked]
