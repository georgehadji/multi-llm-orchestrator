"""Tasks see their own context and the output of the tasks they depend on (DA-04, DA-29)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from orchestrator.api_clients import APIResponse
from orchestrator.application.resumption_service import ResumptionService
from orchestrator.budget import Budget
from orchestrator.engine import Orchestrator
from orchestrator.cache import DiskCache
from orchestrator.infrastructure.state import StateManager, _task_from_dict, _task_to_dict
from orchestrator.models import (
    DesignVariant,
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskResult,
    TaskStatus,
    TaskType,
)

pytestmark = pytest.mark.integration


def _task(task_id: str, **kwargs) -> Task:
    kwargs.setdefault("prompt", f"PROMPT-{task_id}")
    return Task(id=task_id, type=TaskType.REASONING, **kwargs)


def _result(task_id: str, output: str, status=TaskStatus.COMPLETED) -> TaskResult:
    return TaskResult(task_id, output, 0.95, Model.GPT_4O_MINI, status=status)


def _upstream(task, tasks, results):
    from orchestrator.domain.upstream_context import with_upstream_context

    return with_upstream_context(task, tasks, results)


async def _no_call(*_a, **_k):
    raise RuntimeError("this test makes no LLM call")


@pytest.fixture
async def orch(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    made = Orchestrator(
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
        budget=Budget(max_usd=5),
    )
    made.client.call = _no_call
    yield made
    await made.state_mgr.close()
    await made.cache.close()


async def test_dependency_output_and_task_context_reach_generation(orch):
    prompts: list[str] = []

    async def call(model=None, prompt="", system="", **_k):
        prompts.append(prompt)
        return APIResponse('{"score": 0.95, "issues": []} OUTPUT-MARKER', model, 1, 1, 0.01)

    orch.client.call = call
    tasks = {"a": _task("a"), "b": _task("b", dependencies=["a"], context="CONTEXT-MARKER")}

    state = await orch.run_project_with_tasks("d", "c", tasks, project_id="p")

    first_b = next(p for p in prompts if "PROMPT-b" in p)
    assert "CONTEXT-MARKER" in first_b
    assert "OUTPUT-MARKER" in first_b
    # The saved task is unchanged, or a resumed run would add the output twice.
    assert state.tasks["b"].context == "CONTEXT-MARKER"


async def test_resumed_task_sees_what_was_finished_before(orch):
    tasks = {"a": _task("a"), "b": _task("b", dependencies=["a"])}
    done = {"a": _result("a", "OUTPUT-MARKER")}
    saved = ProjectState(
        "d", "c", Budget(max_usd=5), tasks, done, {}, ProjectStatus.TIMEOUT, ["a", "b"]
    )
    seen: list[Task] = []

    async def execute(task, policy=None):
        seen.append(task)
        return _result(task.id, "ok")

    await ResumptionService(Budget(max_usd=5), {}, execute, orch._determine_final_status).resume(
        saved
    )

    assert [t.id for t in seen] == ["b"]
    assert "OUTPUT-MARKER" in seen[0].context
    assert tasks["b"].context == ""


async def test_codebase_task_sees_its_dependency(orch, tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "main.py").write_text("x = 1\n", encoding="utf-8")
    tasks = {
        "a": Task(id="a", type=TaskType.CODE_GEN, prompt="a", target_path="a.py"),
        "b": Task(
            id="b", type=TaskType.CODE_GEN, prompt="b", target_path="b.py", dependencies=["a"]
        ),
    }

    async def decompose(*_a, **_k):
        return tasks

    monkeypatch.setattr(
        "orchestrator.codebase.decomposer.CodebaseDecomposer",
        lambda **_k: SimpleNamespace(decompose=decompose),
    )
    seen: dict[str, Task] = {}

    async def execute(task, policy=None):
        seen[task.id] = task
        return _result(task.id, f"{task.id}_marker = 1\n")

    orch._execute_task = execute

    await orch.modify_codebase(repo, "add two files", dry_run=True)

    assert "a_marker" in seen["b"].context
    assert "a.py" in seen["b"].context


async def test_models_tried_by_a_failed_attempt_are_not_saved(orch):
    """A resumed run must choose its model again, not return to the one that failed."""
    tasks = {"a": _task("a", context="own"), "b": _task("b", dependencies=["a"])}

    async def execute(task, policy=None):
        task.preferred_model = Model.GPT_4O_MINI
        task.revision_context = "notes"
        return _result(task.id, "text")

    orch._execute_task = execute

    state = await orch.run_project_with_tasks("d", "c", tasks, project_id="p")

    for task in state.tasks.values():
        assert (task.preferred_model, task.revision_context) == (None, "")


@pytest.mark.parametrize("malformed", [["use", "a"], {"note": "x"}])
def test_context_and_dependencies_of_the_wrong_type_do_not_fail_a_task(malformed):
    results = {"a": _result("a", "GOOD")}

    context = _upstream(_task("z", dependencies=["a"], context=malformed), {}, results).context
    assert str(malformed) in context and "GOOD" in context

    for dependencies in (None, [{"id": "a"}]):
        assert _upstream(_task("z", dependencies=dependencies), {}, results).context == ""


def test_edit_blocks_of_a_dependency_are_shown_as_plain_new_code():
    edit = "<<<<<<< SEARCH\nold()\n=======\nnew()\n>>>>>>> REPLACE"
    tasks = {"a": Task(id="a", type=TaskType.MODIFY_FILE, prompt="p", target_path="a.py")}
    results = {"a": _result("a", f"{edit}\n\n{edit.replace('new', 'newer')}")}

    context = _upstream(_task("z", dependencies=["a"]), tasks, results).context

    assert "new()" in context and "newer()" in context
    assert not any(mark in context for mark in ("old()", "SEARCH", "====", "REPLACE"))


def _budget_stopped(score=0.5) -> TaskResult:
    result = _result("a", "paid answer", TaskStatus.DEGRADED)
    result.score = score
    result.metadata["stop_reason"] = "budget_exhausted"
    return result


@pytest.mark.parametrize(
    "rerun, output, status",
    [
        (_result("a", "better"), "better", ProjectStatus.SUCCESS),
        (_result("a", "", TaskStatus.FAILED), "paid answer", ProjectStatus.PARTIAL_SUCCESS),
    ],
)
async def test_answer_that_the_budget_cut_short_can_be_improved_by_a_resume(
    orch, rerun, output, status
):
    if rerun.status == TaskStatus.FAILED:
        rerun.metadata["stop_reason"] = "budget_exhausted"
    saved = ProjectState(
        "d", "c", Budget(), {"a": _task("a")}, {"a": _budget_stopped()}, {}, None, ["a"]
    )
    assert orch._determine_final_status(saved) == ProjectStatus.PARTIAL_SUCCESS

    async def execute(task, policy=None):
        return rerun

    state = await ResumptionService(Budget(), {}, execute, orch._determine_final_status).resume(
        saved
    )

    assert (state.results["a"].output, state.status) == (output, status)


def test_only_usable_outputs_of_direct_dependencies_are_added():
    tasks = {t: _task(t) for t in "abcd"}
    task = _task("z", dependencies=["a", "b", "c", "missing"])
    results = {
        "a": _result("a", "GOOD"),
        "b": _result("b", "BROKEN", TaskStatus.FAILED),
        "c": _result("c", "  \n"),
        "d": _result("d", "UNRELATED"),
    }

    context = _upstream(task, tasks, results).context

    assert "GOOD" in context
    assert not any(word in context for word in ("BROKEN", "UNRELATED", "missing", "of c"))


def test_task_without_usable_dependencies_is_unchanged():
    task = _task("z", dependencies=["a"], context="own")

    assert _upstream(task, {}, {}).context == "own"


def test_outputs_share_one_limit_and_a_cut_is_marked():
    tasks = {t: _task(t) for t in "abc"}
    results = {
        "a": _result("a", "A" * 100_000),
        "b": _result("b", "B" * 100_000),
        "c": _result("c", "Q" * 50),
    }

    context = _upstream(_task("z", dependencies=["a", "b", "c"]), tasks, results).context

    # A short output leaves its share to the long ones.
    assert context.count("A" * 50) == context.count("B" * 50) == 19_975 // 50
    assert context.count("Q") == 50
    assert context.count("Cut here") == 2


def test_saved_task_keeps_the_fields_generation_reads():
    task = _task(
        "t",
        target_language="html",
        mode="m",
        revision_context="fix the header",
        preferred_model=Model.GPT_4O_MINI,
        design_variant=DesignVariant.SOFT,
    )

    assert _task_from_dict(_task_to_dict(task)) == task


@pytest.mark.parametrize("extra", [{}, {"preferred_model": "gone/model", "design_variant": "gone"}])
def test_old_or_unknown_saved_values_load_as_defaults(extra):
    saved = {"id": "t", "type": TaskType.REASONING.value, "prompt": "p", **extra}

    task = _task_from_dict(saved)

    assert (task.mode, task.revision_context) == ("", "")
    assert (task.preferred_model, task.design_variant) == (None, None)
