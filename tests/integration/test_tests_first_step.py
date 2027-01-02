"""Tests-first: with it on, a code task's tests are written first and really run."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from orchestrator.budget import Budget
from orchestrator.cache import DiskCache
from orchestrator.cost_optimization import OptimizationConfig, get_optimization_config
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure import sandboxes
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import Model, Task, TaskStatus, TaskType
from orchestrator.policy import Policy, PolicySet
from orchestrator.tdd_config import get_tdd_profile

pytestmark = pytest.mark.integration

GOOD = "```python\ndef add(a, b):\n    return a + b\n```"
BAD = "```python\ndef add(a, b):\n    return a - b\n```"
TESTS = "```python\nfrom main import add\n\n\ndef test_add():\n    assert add(1, 2) == 3\n```"


@pytest.fixture
async def run(tmp_path, monkeypatch):
    """Run one task with scripted model answers; returns (result, calls, orchestrator)."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    # Stands in for Docker, which CI does not have.
    monkeypatch.setattr(sandboxes, "_docker_available", lambda: True)
    monkeypatch.setattr(sandboxes, "_docker_sandbox", sandboxes.SubprocessSandbox)
    config = get_optimization_config()
    monkeypatch.setattr(config, "enable_tdd_first", True)
    monkeypatch.setattr(config, "tdd_quality_tier", "balanced")
    made = []

    async def _run(code=GOOD, repaired=GOOD, tests=TESTS, policies=(), max_usd=5.0, **task_args):
        orch = Orchestrator(
            budget=Budget(max_usd=max_usd),
            cache=DiskCache(tmp_path / "c.db"),
            state_manager=StateManager(tmp_path / "s.db"),
        )
        made.append(orch)
        calls = []

        async def dispatch(*, model_id, messages, **_k):
            system, prompt = messages[0]["content"], messages[-1]["content"]
            if "expert software tester" in system:
                kind, text = "tests", tests
            elif "debugging code" in system:
                kind, text = "repair", repaired
            elif "Adversarial code reviewer" in system:
                kind, text = "score", '{"score": 0.95, "issues": []}'
            elif "write add" in prompt and (
                "def add" not in prompt or "[Your previous response]" in prompt
            ):  # a review shows the code too
                kind, text = "code", code
            else:
                kind, text = "other", "fine"
            calls.append((kind, model_id, prompt))
            return APIResponse(text, Model(model_id), 1, 1, 0.01)

        orch.client._dispatch = dispatch
        args = {"type": TaskType.CODE_GEN, "target_language": "python", **task_args}
        task = Task(id="t", prompt="write add", **args)

        async def decompose(*_a, **_k):
            return SimpleNamespace(succeeded=True, tasks={"t": task}, error=None)

        orch._project_runner._generator = SimpleNamespace(decompose=decompose)
        state = await orch.run_project(
            "d", "c", policy_set=PolicySet(global_policies=list(policies))
        )
        return state.results["t"], calls, orch

    yield _run
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


def _kinds(calls):
    return [kind for kind, _, _ in calls]


async def test_tests_are_written_before_the_code_and_run_against_it(run):
    result, calls, orch = await run()
    kinds = _kinds(calls)
    assert kinds.index("tests") < kinds.index("code")
    code_prompt = next(p for kind, _, p in calls if kind == "code")
    assert "def test_add" in code_prompt
    assert (result.tests_passed, result.tests_total) == (1, 1)
    assert "def test_add" in result.test_files["test_main.py"]
    assert "return a + b" in result.output
    assert result.status == TaskStatus.COMPLETED


async def test_failing_code_is_repaired_until_the_tests_pass(run):
    result, calls, _ = await run(code=BAD)
    assert _kinds(calls).count("repair") == 1
    assert "return a + b" in result.output
    assert result.tests_passed == 1


async def test_a_later_revision_that_breaks_the_tests_is_dropped(run):
    """Preflight asks for a rewrite of an answer with a placeholder; the new one is wrong."""
    result, calls, _ = await run(code=BAD, repaired=GOOD.replace("a + b", "a + b  # [TODO] docs"))
    assert _kinds(calls).count("code") == 2
    assert "return a + b" in result.output
    assert (result.tests_passed, result.tests_total) == (1, 1)


async def test_every_call_is_charged_to_the_budget(run):
    _, calls, orch = await run(code=BAD)
    budget = orch._run_ctx.budget
    paid = [kind for kind in _kinds(calls) if kind in ("tests", "code", "repair")]
    assert {"tests", "code", "repair"} == set(paid)
    assert budget.phase_spent["generation"] == pytest.approx(0.01 * len(paid))


async def test_tests_use_the_tier_model_when_the_policy_allows_it(run):
    _, calls, _ = await run()
    expected = get_tdd_profile("balanced").get_model("test_generation", "balanced")
    assert next(m for k, m, _ in calls if k == "tests") == expected


async def test_a_blocked_tier_model_is_replaced(run):
    block = Policy(name="p", blocked_providers=["anthropic"])
    result, calls, _ = await run(policies=[block])
    used = [m for k, m, _ in calls if k == "tests"]
    assert used and not [m for m in used if m.startswith("anthropic/")]
    assert result.tests_passed == 1


async def test_unusable_tests_leave_the_ordinary_code_in_place(run):
    broken = "```python\nimport no_such_module\n\n\ndef test_x():\n    assert True\n```"
    result, calls, _ = await run(tests=broken)
    assert "repair" not in _kinds(calls)
    assert "return a + b" in result.output
    assert result.tests_total == 0


@pytest.mark.parametrize(
    "args",
    [
        {"target_language": "html"},
        {"target_language": "", "target_path": "Dockerfile"},
        {"target_path": "tests/test_add.py"},
        {"type": TaskType.REASONING},
    ],
    ids=["html", "dockerfile", "test-file", "not-code"],
)
async def test_only_python_source_gets_tests(run, args):
    _, calls, _ = await run(**args)
    assert "tests" not in _kinds(calls)


async def test_it_can_be_switched_off(run, monkeypatch):
    monkeypatch.setattr(get_optimization_config(), "enable_tdd_first", False)
    result, calls, _ = await run()
    assert "tests" not in _kinds(calls)
    assert result.tests_total == 0


def test_it_is_off_unless_asked_for():
    """Project files and --tdd-first turn it on; nothing else did, or paid for it."""
    assert OptimizationConfig().enable_tdd_first is False


@pytest.mark.parametrize("tier", ["auto", "subprocess"])
async def test_without_docker_the_step_is_skipped_and_nothing_runs(run, monkeypatch, caplog, tier):
    async def refuse(*_a, **_k):
        raise AssertionError("generated code ran outside Docker")

    monkeypatch.setenv("ORCH_SANDBOX_TIER", tier)
    monkeypatch.setattr(sandboxes, "_docker_available", lambda: False)
    monkeypatch.setattr("orchestrator.testing.first_generator.TestFirstGenerator.check", refuse)
    result, calls, _ = await run()
    assert "tests" not in _kinds(calls)
    assert "return a + b" in result.output
    assert result.tests_total == 0
    assert "Tests-first is skipped" in caplog.text
