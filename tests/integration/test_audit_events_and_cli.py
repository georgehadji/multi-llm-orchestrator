"""Events and the command line report what really happened.

Covers DA-03, DA-21, DA-28, DA-42, DA-43 and DA-44.
"""

from __future__ import annotations

import argparse
import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

import orchestrator.entrypoints.cli_dispatch as cli
from orchestrator.analysis.progress import ProgressRenderer
from orchestrator.application.cli_helpers import _default_output_dir
from orchestrator.application.project_runner import _detect_primary_language
from orchestrator.budget import Budget
from orchestrator.cache import DiskCache
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import (
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskResult,
    TaskStatus,
    TaskType,
)
from orchestrator.unified_events.core import TaskStartedEvent, UnifiedEventBus

pytestmark = pytest.mark.integration

ANSWER = "a good answer"


def _result(task_id: str, status=TaskStatus.COMPLETED, **kwargs) -> TaskResult:
    kwargs.setdefault("cost_usd", 0.25)
    return TaskResult(task_id, ANSWER, 0.95, Model.GPT_4O_MINI, status=status, **kwargs)


def _tasks(*ids: str) -> dict[str, Task]:
    return {i: Task(id=i, type=TaskType.REASONING, prompt=f"PROMPT-{i}") for i in ids}


@pytest.fixture
async def make(tmp_path, monkeypatch):
    """Build engines that answer every task without a network call."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    made: list[Orchestrator] = []

    def build(tasks=None, execute=None, budget=None, **_ignored) -> Orchestrator:
        orch = Orchestrator(
            cache=DiskCache(tmp_path / "c.db"),
            state_manager=StateManager(tmp_path / "s.db"),
            budget=budget or Budget(max_usd=5),
        )

        async def no_call(*_a, **_k):
            raise RuntimeError("this test makes no LLM call")

        async def answer(task, policy=None):
            return _result(task.id)

        async def decompose(*_a, **_k):
            plan = tasks if tasks is not None else _tasks("t")
            return SimpleNamespace(succeeded=bool(plan), tasks=plan, error="no plan")

        orch.client.call = no_call
        orch._pipeline_executor.execute = execute or answer
        orch._project_runner._generator = SimpleNamespace(decompose=decompose)
        made.append(orch)
        return orch

    yield build
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


async def _stream(orch, project_id="p"):
    return [e async for e in orch.run_project_streaming("describe a thing", "clear", project_id)]


def _kinds(events):
    return [e.event_type.value for e in events]


# ── DA-28: events ────────────────────────────────────────────────────────────


async def test_streaming_yields_task_and_project_events_on_every_run(make):
    orch = make()

    for project_id in ("p1", "p2"):
        events = await _stream(orch, project_id)
        assert _kinds(events) == [
            "project_started",
            "task_started",
            "task_completed",
            "project_completed",
        ]
        assert {e.aggregate_id for e in events} == {project_id}


async def test_completed_event_counts_the_tasks(make):
    async def execute(task, policy=None):
        if task.id == "crash":
            raise ValueError("boom")
        status = TaskStatus.FAILED if task.id == "fail" else TaskStatus.COMPLETED
        return _result(task.id, status, critique="not good enough")

    events = await _stream(make(_tasks("ok", "fail", "crash"), execute))

    assert events[-1].metadata["tasks_completed"] == 1
    assert events[-1].metadata["tasks_failed"] == 2
    failed = {e.metadata["task_id"]: e.metadata["error"] for e in events if "error" in e.metadata}
    assert failed == {"fail": "not good enough", "crash": "boom"}


async def test_resumed_run_reports_its_tasks_and_its_end(make):
    orch = make()
    tasks = _tasks("done", "left")
    saved = ProjectState(
        "describe a thing",
        "clear",
        Budget(max_usd=5),
        tasks=tasks,
        results={"done": _result("done")},
        status=ProjectStatus.PARTIAL_SUCCESS,
        execution_order=list(tasks),
    )
    await orch.state_mgr.save_project("p", saved)

    events = await _stream(orch)

    assert _kinds(events) == [
        "project_started",
        "task_started",
        "task_completed",
        "project_completed",
    ]
    assert events[1].metadata["task_id"] == "left"
    assert events[-1].metadata["tasks_completed"] == 2


async def test_run_without_a_plan_still_ends_with_a_completed_event(make):
    events = await _stream(make(tasks={}))

    assert events[-1].event_type.value == "project_completed"
    assert events[-1].metadata["status"] == "SYSTEM_FAILURE"


@pytest.mark.parametrize("entered", [True, False])
async def test_overlapping_streams_get_only_their_own_events(make, entered):
    """The runs of one engine take turns, so a waiting stream must not see the other run."""
    orch = make()
    if entered:
        await orch.__aenter__()
    try:
        streams = await asyncio.gather(_stream(orch, "p1"), _stream(orch, "p2"))
    finally:
        if entered:
            await orch.__aexit__(None, None, None)

    for project_id, events in zip(("p1", "p2"), streams):
        assert {e.aggregate_id for e in events} == {project_id}
        assert _kinds(events).count("project_completed") == 1


async def test_run_without_a_stream_leaves_no_events_behind(make, caplog):
    orch = make()

    await orch.run_project("describe a thing", "clear", "quiet")

    assert orch._c.event_bus._event_queue.empty()
    assert "called before start()" not in caplog.text


async def test_event_bus_can_be_started_again_after_a_stop():
    bus = UnifiedEventBus()
    seen: list = []

    async def record(event):
        seen.append(event)

    bus.subscribe(record)
    for _ in range(2):
        await bus.start()
        await bus.publish(TaskStartedEvent("t", "t", "code_generation"))
        await bus.stop()

    assert len(seen) == 2


async def test_progress_shows_the_real_numbers(make, capsys):
    async def execute(task, policy=None):
        return _result(task.id, TaskStatus.DEGRADED, iterations=3)

    renderer = ProgressRenderer()
    for event in await _stream(make(_tasks("a", "b"), execute)):
        renderer.handle(event)

    shown = capsys.readouterr().err
    assert "2 tasks" in shown
    assert "~ a  score=0.950  $0.2500  iters=3  [1/2]" in shown


# ── DA-03, DA-21, DA-42: the command line ────────────────────────────────────


def _args(tmp_path, **kwargs) -> argparse.Namespace:
    defaults = {
        "project": "summarise a topic",
        "criteria": "clear",
        "budget": 1.0,
        "time": 100,
        "concurrency": 3,
        "output_dir": str(tmp_path / "out"),
        "quiet": True,
        "verbose": False,
        "agent_profile": None,
        "tdd_first": False,
        "tdd_quality": "standard",
        "tdd_max_iterations": 3,
        "tdd_min_coverage": 0.0,
        "dependency_report": False,
        "project_id": "",
        "resume": "",
        "file": "",
        "from_speckit": "",
        "raw_tasks": True,
        "new_project": True,
        "no_enhance": True,
        "tracing": False,
        "otlp_endpoint": None,
    }
    return argparse.Namespace(**{**defaults, **kwargs})


def _spec_file(tmp_path) -> str:
    path = tmp_path / "spec.yaml"
    path.write_text(
        "project: summarise a topic\ncriteria: clear\nbudget_usd: 1.0\n",
        encoding="utf-8",
    )
    return str(path)


def _speckit_dir(tmp_path) -> str:
    folder = tmp_path / "speckit"
    folder.mkdir()
    (folder / "tasks.md").write_text("# Tasks\n\n- [ ] T001 Write a summary\n", encoding="utf-8")
    (folder / "spec.md").write_text("# Spec\n\nA summary.\n", encoding="utf-8")
    (folder / "plan.md").write_text("# Plan\n\nWrite it.\n", encoding="utf-8")
    return str(folder)


@pytest.fixture
def run_cli(make, tmp_path, monkeypatch):
    """Run one of the three CLI paths that read the finished project's state."""

    async def no_tests_run(*_a, **_k):
        return SimpleNamespace(tasks_moved=[], tests_run=[])

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "organize_project_output", no_tests_run)

    async def run(path: str, **engine):
        monkeypatch.setattr(cli, "Orchestrator", lambda **kw: make(**engine, **kw))
        if path == "raw":
            await cli._async_new_project(_args(tmp_path))
        elif path == "file":
            await cli._async_file_project(_args(tmp_path, file=_spec_file(tmp_path)))
        else:
            await cli._async_speckit_project(_args(tmp_path, from_speckit=_speckit_dir(tmp_path)))

    return run


@pytest.mark.parametrize("path", ["raw", "file", "speckit"])
async def test_cli_writes_the_output_when_no_project_id_was_given(run_cli, tmp_path, path):
    await run_cli(path)

    written = [p for p in (tmp_path / "out").rglob("*") if p.is_file()]
    assert any(ANSWER in p.read_text(encoding="utf-8") for p in written)


@pytest.mark.parametrize("path", ["raw", "file"])
async def test_cli_fails_when_there_is_no_saved_state(run_cli, capsys, path):
    with pytest.raises(SystemExit) as stop:
        await run_cli(path, tasks={})

    assert stop.value.code == 1
    assert "no saved state" in capsys.readouterr().err


@pytest.mark.parametrize("path", ["file", "speckit"])
async def test_cli_fails_when_the_run_crashes(run_cli, monkeypatch, path):
    async def crash(*_a, **_k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(StateManager, "load_project", crash)

    with pytest.raises(SystemExit) as stop:
        await run_cli(path)

    assert stop.value.code == 1


async def test_failed_build_shows_why_keeps_the_task_files_and_exits_with_1(
    tmp_path, monkeypatch, capsys
):
    import orchestrator.app_builder as app_builder

    state = ProjectState(
        "d", "c", Budget(), tasks=_tasks("t"), results={"t": _result("t")}, execution_order=["t"]
    )

    class FakeBuilder:
        async def build(self, **_k):
            return app_builder.AppBuildResult(
                success=False,
                local_verify=SimpleNamespace(errors=["tests failed: test_add"]),
                state=state,
            )

    monkeypatch.setattr(app_builder, "AppBuilder", FakeBuilder)

    with pytest.raises(SystemExit) as stop:
        await cli._async_new_project(_args(tmp_path, raw_tasks=False))

    assert stop.value.code == 1
    assert "tests failed: test_add" in capsys.readouterr().out
    written = [p for p in (tmp_path / "out" / "tasks").rglob("*") if p.is_file()]
    assert any(ANSWER in p.read_text(encoding="utf-8") for p in written)


async def test_build_that_crashes_after_the_run_keeps_the_paid_state(tmp_path, monkeypatch):
    from orchestrator.app_builder import AppBuilder

    builder = AppBuilder()
    state = ProjectState("d", "c", Budget(), tasks=_tasks("t"), results={"t": _result("t")})

    async def value(result):
        return result

    def crash(*_a, **_k):
        raise OSError("disk full")

    monkeypatch.setattr(
        builder._advisor,
        "analyze",
        lambda *_a: value(
            SimpleNamespace(app_type="x", structural_pattern="", topology="", detected_from="")
        ),
    )
    monkeypatch.setattr(builder._scaffold, "scaffold", lambda *_a: {})
    monkeypatch.setattr(builder, "_run_orchestrator", lambda *_a, **_k: value(state))
    monkeypatch.setattr(builder._assembler, "assemble", crash)

    result = await builder.build("d", "c", tmp_path)

    assert (result.success, result.errors, result.state) == (False, ["disk full"], state)


async def test_resuming_an_unknown_project_leaves_no_thread_behind(make, tmp_path, monkeypatch):
    before = {t for t in threading.enumerate() if not t.daemon}
    monkeypatch.setattr(cli, "Orchestrator", make)

    with pytest.raises(SystemExit) as stop:
        await cli._async_resume(_args(tmp_path, resume="nope"))

    assert stop.value.code == 1
    assert {t for t in threading.enumerate() if not t.daemon} <= before


# ── DA-43, DA-44: pure functions ─────────────────────────────────────────────


@pytest.mark.parametrize(
    ("description", "language"),
    [
        ("Build an interactive Python CLI for notes", "python"),
        ("A Django app with a dynamic layout", "python"),
        ("A Python script that checks a website for dead links", "python"),
        ("An interactive React page", "javascript"),
        ("A Flask server and a React frontend", "html"),
        ("A landing page for a bakery", "html"),
        ("An interactive Node.js CLI", "javascript"),
    ],
)
def test_named_language_wins_over_weak_hints(description, language):
    assert _detect_primary_language(description) == language


def test_similar_descriptions_get_different_output_folders():
    base = "build a small web app"

    first, second = (_default_output_dir("", f"{base} for {who}") for who in ("dogs", "cats"))

    assert first != second
    assert first == _default_output_dir("", f"{base} for dogs")
    assert Path(_default_output_dir("", base)).name == "build-a-small-web-app"
