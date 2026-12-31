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


@pytest.mark.parametrize("path", [".git/hooks/pre-commit", ".backups/a.py", ".trash/a.py", "."])
@pytest.mark.parametrize("kind", [TaskType.CODE_GEN, TaskType.MODIFY_FILE, TaskType.DELETE_FILE])
async def test_writer_refuses_its_own_and_git_folders(tmp_path, path, kind):
    before = sorted(tmp_path.rglob("*"))

    applied = await CodebaseWriter(tmp_path).apply(_task(path, kind), _result("```\nx = 1\n```"))

    assert applied is False
    assert sorted(tmp_path.rglob("*")) == before


BLOCK = EDIT.format("a = 1", "a = 10")


@pytest.mark.parametrize(
    "answer",
    [
        "I cannot do this. Install first:\n```bash\npip install x\n```",
        "```sh\ncat <<EOF\n```\nEOF\nrm old\n```",
        "```\na = 2\n```\nor\n```\na = 3\n```",
        BLOCK + "\n<<<<<<< SEARCH\nb = 2\n=======\nb = 20",
        BLOCK + "\n" + EDIT.format("", "c = 3"),
        "```\n<<<<<<< SEARCH\na = 1\n=======\na = 10\n```",
        EDIT.format("a = 1\n=======\nb = 2", "a = 10"),
    ],
    ids=[
        "prose",
        "inner-fence",
        "two-files",
        "cut-off",
        "empty-search",
        "fenced-cut-off",
        "divider",
    ],
)
async def test_unclear_answer_leaves_an_existing_file_alone(tmp_path, answer):
    (tmp_path / "a.yaml").write_text("a = 1\nb = 2\n", encoding="utf-8")

    applied = await CodebaseWriter(tmp_path).apply(_task("a.yaml"), _result(answer))

    assert applied is False
    assert (tmp_path / "a.yaml").read_text(encoding="utf-8") == "a = 1\nb = 2\n"


async def test_only_a_new_secret_blocks_an_edit(tmp_path):
    (tmp_path / "a.py").write_text('token = "dummy"\ny = 1\n', encoding="utf-8")
    writer = CodebaseWriter(tmp_path)

    assert await writer.apply(_task("a.py"), _result(EDIT.format("y = 1", "y = 2"))) is True
    leak = EDIT.format("y = 2", 'password = "hunter22"')
    assert await writer.apply(_task("a.py"), _result(leak)) is False


async def test_unreadable_target_is_a_failed_edit_not_a_crash(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "old.txt").write_bytes(b"caf\xe9\n")
    writer = CodebaseWriter(tmp_path)

    assert await writer.apply(_task("pkg", TaskType.DELETE_FILE), _result("x")) is False
    assert await writer.apply(_task("old.txt"), _result("```\nnew\n```")) is False
    assert (tmp_path / "pkg").is_dir()
    assert (tmp_path / "old.txt").read_bytes() == b"caf\xe9\n"


@pytest.mark.parametrize("eol", [b"\n", b"\r\n"])
async def test_edit_keeps_the_line_endings_of_the_file(tmp_path, eol):
    (tmp_path / "a.txt").write_bytes(b"a = 1" + eol + b"b = 2" + eol)

    assert await CodebaseWriter(tmp_path).apply(_task("a.txt"), _result(BLOCK)) is True
    assert (tmp_path / "a.txt").read_bytes() == b"a = 10" + eol + b"b = 2" + eol


async def test_task_id_used_as_a_file_name_cannot_leave_the_repo(tmp_path):
    (tmp_path / "repo").mkdir()

    applied = await CodebaseWriter(tmp_path / "repo").apply(
        _task("", TaskType.CODE_GEN, task_id="../x"), _result("x = 1")
    )

    assert applied is False
    assert not (tmp_path / "x.py").exists()
