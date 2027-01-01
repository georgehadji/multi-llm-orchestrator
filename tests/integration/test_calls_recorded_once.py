"""Each model call reaches the telemetry exactly once (DA-50).

One task runs through the real pipeline. Only the provider call is faked.
"""

from __future__ import annotations

from collections import Counter

import pytest

from orchestrator.budget import Budget
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import Model, Task, TaskType

pytestmark = pytest.mark.integration


@pytest.fixture
async def orch(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    made = Orchestrator(
        budget=Budget(max_usd=5),
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
    )
    yield made
    await made.state_mgr.close()
    await made.cache.close()


def _recorded(orch, field: str) -> Counter:
    profiles = orch._telemetry._profiles
    return Counter({m: getattr(p, field) for m, p in profiles.items() if getattr(p, field)})


async def test_each_call_is_counted_once(orch):
    sent: Counter = Counter()

    async def dispatch(*, model_id, messages, **_kwargs):
        model = Model(model_id)
        sent[model] += 1
        judge = "Adversarial code reviewer" in messages[0]["content"]
        return APIResponse('{"score": 0.95}' if judge else "An answer.", model, 1, 1, 0.001)

    orch.client._dispatch = dispatch
    await orch._execute_task(Task(id="t", type=TaskType.REASONING, prompt="explain it"))

    assert sum(sent.values()) >= 3  # author, reviewer, judge
    assert _recorded(orch, "call_count") == sent


async def test_each_failed_call_is_counted_once(orch):
    sent: Counter = Counter()

    async def dispatch(*, model_id, **_kwargs):
        sent[Model(model_id)] += 1
        raise RuntimeError("provider down")

    orch.client._dispatch = dispatch
    await orch._execute_task(Task(id="t", type=TaskType.REASONING, prompt="explain it"))

    assert sent
    assert _recorded(orch, "failure_count") == sent
