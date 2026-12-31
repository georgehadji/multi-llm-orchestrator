"""Regression tests for the file-writing audit findings (DA-02, DA-15, DA-16)."""

from __future__ import annotations

import pytest

from orchestrator.app_assembler import AppAssembler
from orchestrator.assembler import ProjectAssembler
from orchestrator.budget import Budget
from orchestrator.codebase.writer import CodebaseWriter
from orchestrator.models import (
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskResult,
    TaskType,
)

pytestmark = pytest.mark.unit


def _task(path: str, kind: TaskType = TaskType.MODIFY_FILE, task_id: str = "t") -> Task:
    task = Task(id=task_id, type=kind, prompt="p", target_path=path)
    object.__setattr__(task, "modification_strategy", "replace")
    return task


def _result(output: str, task_id: str = "t") -> TaskResult:
    return TaskResult(task_id, output, 0.9, Model.GPT_4O_MINI)


def _state(outputs: dict[str, tuple[Task, str]]) -> ProjectState:
    return ProjectState(
        "A <web> project",
        "works",
        Budget(max_usd=1),
        {k: t for k, (t, _) in outputs.items()},
        {k: _result(o, k) for k, (_, o) in outputs.items()},
        {},
        ProjectStatus.SUCCESS,
        list(outputs),
    )


@pytest.mark.parametrize("kind", [TaskType.CODE_GEN, TaskType.MODIFY_FILE, TaskType.DELETE_FILE])
async def test_writer_refuses_a_path_outside_the_repo(tmp_path, kind):
    repo = tmp_path / "repo"
    repo.mkdir()
    victim = tmp_path / "victim.py"
    victim.write_text("keep = 1\n", encoding="utf-8")

    assert await CodebaseWriter(repo).apply(_task("../victim.py", kind), _result("x = 1")) is False
    assert victim.read_text(encoding="utf-8") == "keep = 1\n"


def test_assemblers_refuse_a_path_outside_the_output_dir(tmp_path):
    victim = tmp_path / "victim.py"
    victim.write_text("keep = 1\n", encoding="utf-8")
    task = _task("../victim.py", TaskType.CODE_GEN)
    out = tmp_path / "out"

    report = AppAssembler().assemble({"t": _result("x = 1")}, {"t": task}, {}, out)
    result = ProjectAssembler(_state({"t": (task, "x = 1")})).assemble(out)

    assert victim.read_text(encoding="utf-8") == "keep = 1\n"
    assert report.files_written == []
    assert result.errors


def test_appbuilder_assembler_is_the_fixed_one():
    from orchestrator.appbuilder import assembler

    assert assembler.AppAssembler is AppAssembler
