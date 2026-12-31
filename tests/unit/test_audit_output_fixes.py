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


EDIT = "<<<<<<< SEARCH\n{}\n=======\n{}\n>>>>>>> REPLACE"


async def test_search_replace_edits_the_file_in_the_repo_not_the_cwd(tmp_path):
    (tmp_path / "calc.py").write_text("a = 1\nb = 2\n", encoding="utf-8")

    applied = await CodebaseWriter(tmp_path).apply(
        _task("calc.py"), _result(EDIT.format("a = 1", "a = 10"))
    )

    assert applied is True
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == "a = 10\nb = 2\n"


async def test_edit_that_does_not_match_leaves_the_file_alone(tmp_path):
    (tmp_path / "calc.py").write_text("a = 1\n", encoding="utf-8")

    applied = await CodebaseWriter(tmp_path).apply(
        _task("calc.py"), _result(EDIT.format("missing line", "x"))
    )

    assert applied is False
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == "a = 1\n"


async def test_fenced_answer_is_written_without_the_fence(tmp_path):
    (tmp_path / "calc.py").write_text("a = 1\n", encoding="utf-8")

    await CodebaseWriter(tmp_path).apply(_task("calc.py"), _result("```python\na = 2\n```"))

    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == "a = 2"


@pytest.mark.parametrize("name", ["app.js", "README.md", "calc.py"])
@pytest.mark.parametrize("answer", ["I cannot make that change.", "Done"])
async def test_answer_without_an_edit_leaves_an_existing_file_alone(tmp_path, name, answer):
    (tmp_path / name).write_text("a = 1\n", encoding="utf-8")

    applied = await CodebaseWriter(tmp_path).apply(_task(name), _result(answer))

    assert applied is False
    assert (tmp_path / name).read_text(encoding="utf-8") == "a = 1\n"


async def test_code_block_inside_a_document_is_kept(tmp_path):
    text = "# Usage\n\n```python\nrun()\n```\n\nDone."

    await CodebaseWriter(tmp_path).apply(_task("USE.md", TaskType.CODE_GEN), _result(text))

    assert (tmp_path / "USE.md").read_text(encoding="utf-8") == text


async def test_new_content_with_a_syntax_error_is_refused(tmp_path):
    (tmp_path / "calc.py").write_text("a = 1\n", encoding="utf-8")

    applied = await CodebaseWriter(tmp_path).apply(_task("calc.py"), _result("def f(:\n  pass"))

    assert applied is False
    assert (tmp_path / "calc.py").read_text(encoding="utf-8") == "a = 1\n"


async def test_rollback_restores_each_file_and_removes_new_ones(tmp_path):
    for folder in ("a", "b"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "util.py").write_text(f"{folder} = 0\n", encoding="utf-8")
    writer = CodebaseWriter(tmp_path)
    assert await writer.apply(_task("a/util.py"), _result("```python\nx = 1\n```"))
    assert await writer.apply(_task("b/util.py"), _result("```python\nx = 2\n```"))
    await writer.apply(_task("new.py", TaskType.CODE_GEN), _result("x = 3"))

    writer.rollback_all()

    assert (tmp_path / "a/util.py").read_text(encoding="utf-8") == "a = 0\n"
    assert (tmp_path / "b/util.py").read_text(encoding="utf-8") == "b = 0\n"
    assert not (tmp_path / "new.py").exists()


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


async def test_rollback_restores_a_file_named_in_two_ways(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "util.py").write_text("x = 0\n", encoding="utf-8")
    writer = CodebaseWriter(tmp_path)
    assert await writer.apply(_task("util.py"), _result("```python\nx = 1\n```"))
    assert await writer.apply(_task("a/../util.py"), _result("```python\nx = 2\n```"))

    writer.rollback_all()

    assert (tmp_path / "util.py").read_text(encoding="utf-8") == "x = 0\n"


async def test_new_file_task_does_not_replace_an_existing_file_with_bare_text(tmp_path):
    (tmp_path / "app.js").write_text("a = 1\n", encoding="utf-8")

    applied = await CodebaseWriter(tmp_path).apply(
        _task("app.js", TaskType.CODE_GEN), _result("I cannot make that change.")
    )

    assert applied is False
    assert (tmp_path / "app.js").read_text(encoding="utf-8") == "a = 1\n"


def test_appbuilder_assembler_is_the_fixed_one():
    from orchestrator.appbuilder import assembler

    assert assembler.AppAssembler is AppAssembler
