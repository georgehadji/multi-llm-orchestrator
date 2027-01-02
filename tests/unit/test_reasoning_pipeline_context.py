"""Every reasoning pipeline runs, and shows the model the task's context."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.models import Task, TaskType
from orchestrator.reasoning.ara_pipelines import (
    AnalogicalPipeline,
    BayesianPipeline,
    DialecticalPipeline,
    PreMortemPipeline,
    ScientificPipeline,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    "cls",
    [
        ScientificPipeline,
        PreMortemPipeline,
        BayesianPipeline,
        DialecticalPipeline,
        AnalogicalPipeline,
    ],
)
async def test_first_phase_receives_the_context(cls):
    client = MagicMock()
    client.call = AsyncMock(
        return_value=SimpleNamespace(text="{}", cost_usd=0.0, input_tokens=1, output_tokens=1)
    )
    task = Task(id="t", type=TaskType.REASONING, prompt="Pick a database")

    await cls(client=client, cache=MagicMock()).execute(task, context="CONTEXT-MARKER")

    first = client.call.await_args_list[0]
    assert "CONTEXT-MARKER" in first.kwargs["prompt"]
