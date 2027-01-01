"""Regression tests: stages and the retry loop (DA-07, DA-09, DA-14, DA-25, DA-30).

Each test runs one task through the real pipeline. Only the provider call is faked.
"""

from __future__ import annotations

import asyncio
import time

import pytest

from orchestrator.budget import Budget
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import Model, Task, TaskStatus, TaskType
from orchestrator.quality import validators

pytestmark = pytest.mark.integration

CODE = "def add(a: int, b: int) -> int:\n    return a + b\n"


@pytest.fixture
async def run(tmp_path, monkeypatch):
    """Run one task. ``answer(role, prompt, model)`` returns the text of each call."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    made = []

    async def _run(task, answer):
        orch = Orchestrator(
            budget=Budget(max_usd=5),
            cache=DiskCache(tmp_path / "c.db"),
            state_manager=StateManager(tmp_path / "s.db"),
        )
        made.append(orch)
        last = ""

        async def dispatch(*, model_id, messages, **_k):
            nonlocal last
            system, prompt = messages[0]["content"], messages[-1]["content"]
            if "Adversarial code reviewer" in system:
                role = "judge"
            elif "You are a code reviewer" in system:
                role = "reviewer"
            elif "claim" in system.lower() or "auditor" in system:
                role = "verifier"
            else:
                role = "author"
            if "[Revision required]" in prompt:
                text = last  # the preflight revision of a short answer changes nothing
            else:
                text = answer(role, prompt, Model(model_id))
            last = text if role == "author" else last
            return APIResponse(text, Model(model_id), 1, 1, 0.001)

        # Below UnifiedClient.call, so its own checks still run.
        orch.client._dispatch = dispatch
        return await orch._execute_task(task)

    yield _run
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


def _task(**kwargs) -> Task:
    return Task(**{"id": "t", "type": TaskType.REASONING, "prompt": "explain it", **kwargs})


def _answers(author, score=0.95, reviewer="fine", verifier="{}"):
    fixed = {
        "judge": f'{{"score": {score}, "issues": []}}',
        "reviewer": reviewer,
        "verifier": verifier,
    }

    def answer(role, prompt, model):
        return author(prompt, model) if role == "author" else fixed[role]

    return answer


# DA-30


async def test_low_quality_code_is_retried_on_another_model(run):
    used = []

    def author(_prompt, model):
        used.append(model)
        return CODE

    await run(_task(type=TaskType.CODE_GEN, prompt="write add"), _answers(author, score=0.4))

    assert len(used) == 3
    assert used[1] != used[0]
