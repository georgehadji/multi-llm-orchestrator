"""One Python project out of many tasks: who writes which file, and do they fit together.

The plan gives every code task a file. Each task is told about all of them, so it can
import what really exists. Afterwards the files are checked against each other, without
running them.
"""

from __future__ import annotations

import ast
import logging
import re
import sys
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..domain.pypi_names import IMPORT_TO_PYPI, requirements_for
from ..models import Task, TaskType

logger = logging.getLogger("orchestrator.application.project_layout")

LAYOUT_RULES = """FILE PLAN (required if the project needs code, else ignore this part):
- This is one Python project. Give every code_generation task a "target_path": the one file
  it writes, relative to the project root, e.g. "app/routers/tasks.py". One task writes one
  file, and no two tasks write the same file.
- Plan every file the project imports, settings and database setup included. Put the code in
  one package named "app". Put Alembic files in "migrations/", and plan "alembic.ini" too.
- A web service needs "app/main.py", which creates `app`, includes every router and creates
  missing database tables at startup.
- "dependencies" must list the tasks that write the files which this task's file imports.
- Tests are code_generation tasks too, with a target_path such as "tests/test_auth.py".
  Never plan a test, a check or a review as an evaluation task.
- Do not plan requirements.txt, pyproject.toml, Dockerfile or README.md: they are generated.
- Every prompt says what its file must define, by name, so that other files can import it."""

_MARK = "FILES OF THIS PROJECT"
# A folder with one of these names holds the files of a tool, not an importable package.
_TOOL_DIRS = {"alembic", "migrations", "versions"}
# Names that models use for a file of the project. On PyPI they are something else.
_PROJECT_NAMES = {
    *("app", "api", "auth", "config", "core", "crud", "database", "db", "dependencies"),
    *("main", "models", "routers", "routes", "schemas", "security", "services", "settings"),
    *("src", "tests", "utils"),
}


_CATCHES_IMPORT = re.compile(r"\b(?:ImportError|ModuleNotFoundError|Exception)\b")


@dataclass(frozen=True)
class Problem:
    """Something that stops the project from working; ``path`` is the file to change."""

    path: str
    message: str

    def __str__(self) -> str:
        return f"{self.path}: {self.message}" if self.path else self.message


# ── Planning ──────────────────────────────────────────────────────────────────


def _clean_path(path: str) -> str:
    """Return *path* as a plain relative path, or "" when it is none."""
    pure = PurePosixPath((path or "").strip().replace("\\", "/"))
    if pure.is_absolute() or ".." in pure.parts or ":" in str(pure) or not pure.name:
        return ""
    return str(pure)


def is_test(path: str) -> bool:
    """True for a test file, or a file that only tests use."""
    pure = PurePosixPath(path)
    return pure.parts[0] == "tests" or pure.name.startswith(("test_", "conftest"))


def in_plan(task: Task) -> bool:
    """True when *task* writes one file of a planned project."""
    return _MARK in str(task.context or "")


def is_planned(tasks: Mapping[str, Task]) -> bool:
    """True when ``share_layout`` has planned these tasks as one project."""
    return any(in_plan(task) for task in tasks.values())


def share_layout(tasks: dict[str, Task]) -> bool:
    """Tell each code task which files the project has. False when there is no file plan."""
    planned = {}
    for tid, task in tasks.items():
        task.target_path = _clean_path(task.target_path)
        if task.target_path and task.type == TaskType.CODE_GEN:
            planned[tid] = task
    if not any(task.target_path.endswith(".py") for task in planned.values()):
        return False

    _chain_same_files(tasks, planned)
    _order_entry_and_tests(tasks, planned)
    listing = "\n".join(
        f"- {path}: {' '.join(prompt.split())[:160]}"
        for path, prompt in {t.target_path: t.prompt for t in planned.values()}.items()
    )
    for task in planned.values():
        task.context = "\n\n".join(
            filter(
                None,
                [
                    str(task.context or ""),
                    f"{_MARK}:\n{listing}\n\n"
                    f"You write {task.target_path}. Your answer is the complete content of that "
                    "file, in one code block, and no other file. Import project files by their "
                    "path from the project root, such as `from app.database import Base`, and "
                    "only files listed above. Do not write a stand-in for another file. "
                    "Settings need a default that works on a developer's computer.",
                ],
            )
        )
    for tid, task in tasks.items():
        if task.type == TaskType.CODE_GEN and tid not in planned:
            logger.warning("Task %s names no file, so its code is not in the project", tid)
    return True


def _reaches(tasks: Mapping[str, Task], start: str, goal: str) -> bool:
    """True when *start* depends on *goal*, directly or not."""
    todo, seen = [start], set()
    while todo:
        tid = todo.pop()
        if tid == goal:
            return True
        if tid not in seen and tid in tasks:
            seen.add(tid)
            todo.extend(d for d in tasks[tid].dependencies or [] if isinstance(d, str))
    return False


def _depend(tasks: Mapping[str, Task], tid: str, on: str) -> None:
    """Let *tid* see the output of *on*, unless that would close a circle."""
    direct = tasks[tid].dependencies or []
    if tid != on and on not in direct and not _reaches(tasks, on, tid):
        tasks[tid].dependencies = [*direct, on]


def _chain_same_files(tasks: Mapping[str, Task], planned: Mapping[str, Task]) -> None:
    """Let the second task for a file start from what the first one wrote."""
    writer: dict[str, str] = {}
    for tid, task in planned.items():
        earlier = writer.get(task.target_path)
        if earlier:
            _depend(tasks, tid, earlier)
            task.prompt += (
                f"\n\n{task.target_path} exists already, written by task {earlier}. Return the "
                "whole file with your change in it, and keep what it does now."
            )
        writer[task.target_path] = tid


def _order_entry_and_tests(tasks: Mapping[str, Task], planned: Mapping[str, Task]) -> None:
    """Write the code first, then the entry file that joins it, then tests and tool files."""
    code = [
        tid
        for tid, t in planned.items()
        if t.target_path.endswith(".py")
        and not is_test(t.target_path)
        and not _TOOL_DIRS & set(PurePosixPath(t.target_path).parts)
    ]
    entries = [tid for tid in code if PurePosixPath(planned[tid].target_path).name == "main.py"]
    for entry in entries:
        for tid in code:
            _depend(tasks, entry, tid)
    for tid, task in planned.items():
        # A migration, a template or a tool's settings: the app starts without them.
        if is_test(task.target_path) or tid not in code:
            for other in entries or code:
                _depend(tasks, tid, other)


# ── The finished files ────────────────────────────────────────────────────────


def project_files(state: Any) -> dict[str, str]:
    """Return path -> content of every planned file that has been written."""
    from ..assembler import _ext_of, _render_content_for_ext  # imports this module in turn

    files: dict[str, str] = {}
    for tid in state.execution_order or list(state.results):
        task, result = state.tasks.get(tid), state.results.get(tid)
        path = task.target_path if task else ""
        if not path or result is None or not (result.output or "").strip():
            continue
        content = _render_content_for_ext(task.type, result.output, _ext_of(Path(path)))
        files[path] = content.rstrip("\n") + "\n"
    for path in list(files):
        parents = list(PurePosixPath(path).parents)[:-1]
        if path.endswith(".py") and not _TOOL_DIRS & {parent.name for parent in parents}:
            for parent in parents:
                files.setdefault(f"{parent}/__init__.py", "")
    return files


def local_names(files: Mapping[str, str]) -> set[str]:
    """Return the names that can be imported from the project root."""
    tops = {PurePosixPath(p).parts[0] for p in files if p.endswith(".py")}
    return {top.removesuffix(".py") for top in tops} - {"alembic"}


def requirements(files: Mapping[str, str]) -> tuple[list[str], list[str]]:
    """Return the requirements to run the project, and those that only its tests add."""
    local = local_names(files)
    run = requirements_for({p: t for p, t in files.items() if not is_test(p)}, local)
    dev = {"pytest>=8.0.0", *requirements_for(files, local)} - set(run)
    return run, sorted(dev)


def web_entry(files: Mapping[str, str]) -> str:
    """Return the server to start as "app.main:app", or "" when the project has none."""
    found = []
    for path, text in files.items():
        if path.endswith(".py") and not is_test(path):
            for node in _parse(text).body:
                if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(
                    node.value, ast.Call
                ):
                    call = ast.unparse(node.value.func).rsplit(".", 1)[-1]
                    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                    name = ast.unparse(targets[0])
                    if call in ("FastAPI", "Starlette") or (
                        name == "app" and path.endswith("main.py")
                    ):
                        found.append((not path.endswith("main.py"), len(path), path, name))
    if not found:
        return ""
    _, _, path, name = min(found)
    return f"{_module(path)}:{name}"


# ── Checking them against each other ──────────────────────────────────────────


def _parse(text: str) -> ast.Module:
    try:
        return ast.parse(text)
    except (SyntaxError, ValueError):
        return ast.Module(body=[], type_ignores=[])


def _module(path: str) -> str:
    return path.removesuffix(".py").removesuffix("/__init__").replace("/", ".")


def _statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Yield the statements that run at import, those inside if, try and with included."""
    for node in body:
        yield node
        for name in ("body", "orelse", "finalbody"):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield from _statements(getattr(node, name, []))
        for handler in getattr(node, "handlers", []):
            yield from _statements(handler.body)


def defined_names(text: str) -> set[str] | None:
    """Return the names a module defines, or None when that cannot be known."""
    names: set[str] = set()
    for node in _statements(_parse(text).body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name == "*":
                    return None
                names.add(alias.asname or alias.name.split(".")[0])
        else:
            stored = (n for n in ast.walk(node) if isinstance(n, ast.Name))
            names.update(n.id for n in stored if isinstance(n.ctx, ast.Store))
    return None if "__getattr__" in names else names


def _optional_imports(tree: ast.Module) -> set[ast.AST]:
    """Return the imports that the code itself expects to fail."""
    return {
        inner
        for node in ast.walk(tree)
        if isinstance(node, ast.Try)
        and any(_CATCHES_IMPORT.search(ast.unparse(h.type)) for h in node.handlers if h.type)
        for statement in node.body
        for inner in ast.walk(statement)
    }


def check_files(files: Mapping[str, str], planned: Mapping[str, Task]) -> list[Problem]:
    """Return what does not fit together. Nothing is run."""
    problems = [
        Problem(task.target_path, "the file was not written")
        for task in planned.values()
        if task.target_path and task.target_path not in files
    ]
    modules = {_module(p): text for p, text in files.items() if p.endswith(".py")}
    packages = {m.rsplit(".", i)[0] for m in modules for i in range(1, m.count(".") + 1)}
    local = local_names(files)
    inner = {part for m in modules for part in m.split(".")} - local

    for path, text in files.items():
        if not path.endswith(".py"):
            continue
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError) as exc:
            line = getattr(exc, "lineno", None)
            problems.append(
                Problem(path, f"syntax error in line {line}: {getattr(exc, 'msg', exc)}")
            )
            continue
        optional = _optional_imports(tree)
        for node in ast.walk(tree):
            if node in optional:
                continue
            for module, names in _imports(node, path):
                top = module.split(".")[0]
                if top in local:
                    message = _missing(module, names, modules, packages)
                elif (
                    top in _PROJECT_NAMES | inner
                    and top not in IMPORT_TO_PYPI
                    and top not in sys.stdlib_module_names
                ):
                    message = f"imports {module}, which is no file of this project"
                else:
                    message = ""
                if message:
                    problems.append(Problem(path, message))

    uses_fastapi = any("fastapi" in text for p, text in files.items() if p.endswith(".py"))
    if uses_fastapi and not web_entry(files):
        entry = next((p for p in files if p.endswith("main.py")), "")
        problems.append(Problem(entry, "no file creates the server, `app = FastAPI()`"))
    return list(dict.fromkeys(problems))


def _imports(node: ast.AST, path: str) -> Iterator[tuple[str, list[str]]]:
    """Yield (absolute module, imported names) of an import statement in *path*."""
    if isinstance(node, ast.Import):
        for alias in node.names:
            yield alias.name, []
    elif isinstance(node, ast.ImportFrom):
        base = list(PurePosixPath(path).parts[: -node.level]) if node.level else []
        module = ".".join([*base, *filter(None, [node.module])])
        if module:
            yield module, [alias.name for alias in node.names]


def _missing(module: str, names: list[str], modules: Mapping[str, str], packages: set[str]) -> str:
    """Say what an import of a project module lacks, or return ""."""
    if module not in modules and module not in packages:
        return f"imports {module}, which is no file of this project"
    known = defined_names(modules.get(module, ""))
    if known is None:
        return ""
    lost = [
        name
        for name in names
        if name != "*" and name not in known and f"{module}.{name}" not in {*modules, *packages}
    ]
    if not lost:
        return ""
    has = ", ".join(sorted(n for n in known if not n.startswith("_"))[:40]) or "nothing"
    return f"imports {', '.join(lost)} from {module}, which defines {has}"
