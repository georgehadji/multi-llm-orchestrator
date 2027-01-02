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
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from ..domain.project_commands import MIGRATION_SETTINGS, PAGE_SCRIPT
from ..domain.pypi_names import IMPORT_TO_PYPI, requirements_for
from ..models import Task, TaskType

logger = logging.getLogger("orchestrator.application.project_layout")

LAYOUT_RULES = """FILE PLAN (required if the project needs code, else ignore this part):
- This is one Python project. Give every code_generation task a "target_path": the one file
  it writes, relative to the project root, e.g. "app/routers/tasks.py". One task writes one
  file, and no two tasks write the same file.
- Plan every file the project imports, settings and database setup included. Put the code in
  one package named "app". Put Alembic files in "migrations/", and plan "alembic.ini" too.
- A web service needs "app/main.py", which creates `app`, includes every router and, only if
  the project has no Alembic migrations, creates missing database tables at startup.
- With Alembic, the migrations alone create the tables: no other file calls `create_all`,
  except the tests for their own temporary database. "migrations/env.py" takes the database
  address from the project's settings.
- "dependencies" must list the tasks that write the files which this task's file imports.
- Tests are code_generation tasks too, with a target_path such as "tests/test_auth.py".
  Never plan a test, a check or a review as an evaluation task.
- Do not plan requirements.txt, pyproject.toml, Dockerfile or README.md: they are generated.
  Nothing can be installed or run, so do not plan a task for that.
- Every prompt says what its file must define, by name, so that other files can import it.
  Keep each prompt under 120 words."""

SAFE_SETTINGS = """Settings that protect the project:
- A secret, such as the key that signs tokens, never has a fixed default value. When its
  environment variable is not set, generate a random one at startup (`secrets.token_urlsafe`)
  and log a warning that names the variable.
- The websites that may call the API (CORS) come from a setting whose default is an empty
  list. Never allow "*"."""


@dataclass(frozen=True)
class LayoutKind:
    """What differs between a Python project and a web project."""

    generated: frozenset[str]
    """Files that are written from the finished code, after the tasks."""
    writing_rules: str
    """What the author of every file must know."""
    python: bool = True
    pages_last: bool = False
    """True when pages use scripts and styles without saying so in an import."""


PYTHON = LayoutKind(
    generated=frozenset({"requirements.txt", "requirements-dev.txt", "README.md"}),
    writing_rules=(
        "Import project files by their "
        "path from the project root, such as `from app.database import Base`, and "
        "only files listed above. Do not write a stand-in for another file. "
        "Settings need a default that works on a developer's computer: the address of a "
        "server such as Redis comes from a setting, and its default is on localhost. Redis, if the project uses it, runs while the tests "
        "run: what goes through it is tested with the real server at that address, not with a "
        "stand-in, and such a test is skipped only when no connection is possible.\n\n"
        f"{SAFE_SETTINGS}"
    ),
)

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
    missing: str = ""
    """The project file that an import expects and nobody wrote."""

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


# The plan may call a task by another name, such as data_extraction for a JSON file.
_OTHER_WRITERS = (TaskType.DATA_EXTRACT, TaskType.WRITING)
REVIEWS = (TaskType.CODE_REVIEW, TaskType.EVALUATE)
_PROSE = ("", ".md", ".txt", ".rst")


def share_layout(tasks: dict[str, Task], request: str = "") -> bool:
    """Tell each code task which files the project has. False when there is no file plan.

    *request* is the project description, which may name the versions to use.
    """
    planned = {}
    for tid, task in tasks.items():
        task.target_path = _clean_path(task.target_path)
        if task.target_path and task.type == TaskType.CODE_GEN:
            planned[tid] = task
    kind = _kind_of([task.target_path for task in planned.values()], request)
    if kind is None:
        return False
    for task in tasks.values():
        # Its author must be able to repair it, like every other file.
        if task.target_path and task.type in _OTHER_WRITERS:
            if PurePosixPath(task.target_path).suffix not in _PROSE:
                task.type = TaskType.CODE_GEN
    planned = {t: k for t, k in tasks.items() if k.target_path and k.type == TaskType.CODE_GEN}

    _drop_tasks_without_file(tasks, planned, kind)
    _chain_same_files(tasks, planned)
    if kind.python:
        _order_entry_and_tests(tasks, planned)
    elif kind.pages_last:
        _order_pages(tasks, planned)
    listing = "\n".join(
        f"- {path}: {' '.join(prompt.split())[:160]}"
        for path, prompt in {t.target_path: t.prompt for t in planned.values()}.items()
    )
    for task in planned.values():
        task.context = "\n\n".join(
            filter(None, [str(task.context or ""), _briefing(task.target_path, listing, kind)])
        )
    for tid, task in tasks.items():
        if task.type in REVIEWS and tid not in planned:
            for other in planned:
                _depend(tasks, tid, other)
            note = (
                f"The project has exactly these files, and all of them are written:\n{listing}\n\n"
                "You may see only some of them, or only the start of a long one. Never call a "
                "file of this list missing, and do not judge code that you do not see."
            )
            task.context = "\n\n".join(filter(None, [str(task.context or ""), note]))
    return True


def _kind_of(paths: Collection[str], request: str) -> LayoutKind | None:
    """Return which kind of project *paths* make, or None for no file plan."""
    from .web_kinds import kind_of_files  # needs this module in turn

    web = kind_of_files(paths, request)
    if web is not None:
        return web.layout
    return PYTHON if any(path.endswith(".py") for path in paths) else None


def _drop_tasks_without_file(
    tasks: dict[str, Task], planned: dict[str, Task], kind: LayoutKind
) -> None:
    """Leave out code tasks that write no file of the project, such as "install packages"."""
    for tid, task in list(tasks.items()):
        if task.type != TaskType.CODE_GEN or task.target_path not in {"", *kind.generated}:
            continue
        logger.warning("Task %s writes no file of the project, so it is left out", tid)
        del tasks[tid]
        planned.pop(tid, None)
        for other in tasks.values():
            if tid in (other.dependencies or []):
                rest = [dep for dep in other.dependencies if dep != tid]
                inherited = [dep for dep in task.dependencies or [] if dep not in rest]
                other.dependencies = [*rest, *inherited]


def add_writer(tasks: dict[str, Task], path: str, importers: Mapping[str, str]) -> str:
    """Plan the file *path*, which the plan forgot. *importers* is path -> code. Return its id."""
    tid = "added_" + re.sub(r"\W+", "_", path.removesuffix(".py"))
    like = next(task for task in tasks.values() if in_plan(task))
    uses = "\n\n".join(f"{name}:\n```\n{code}```" for name, code in importers.items())
    task = Task(
        id=tid,
        type=TaskType.CODE_GEN,
        prompt=f"Write {path}. These files need it, so provide everything that they use, "
        f"the way they use it:\n\n{uses}",
        acceptance_threshold=like.acceptance_threshold,
        max_output_tokens=like.max_output_tokens,
        target_path=path,
    )
    listing, rules = str(like.context).split(f"{_MARK}:\n", 1)[1].split("\n\n", 1)
    rules = rules.replace(f"You write {like.target_path}.", f"You write {path}.", 1)
    task.context = f"{_MARK}:\n{listing}\n- {path}\n\n{rules}"
    tasks[tid] = task
    return tid


def _briefing(path: str, listing: str, kind: LayoutKind) -> str:
    """What the writer of *path* must know about the project."""
    return (
        f"{_MARK}:\n{listing}\n\n"
        f"You write {path}. Your answer is the complete content of that "
        f"file, in one code block, and no other file. {kind.writing_rules}"
    )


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


def _order_pages(tasks: Mapping[str, Task], planned: Mapping[str, Task]) -> None:
    """Write the scripts first, then the pages, and last the styles.

    Styles that were written first had to guess the structure and the class names.
    """
    styles = [tid for tid, task in planned.items() if task.target_path.endswith(".css")]
    scripts = [
        tid
        for tid, task in planned.items()
        if task.target_path.endswith((".js", ".mjs"))
        and not is_test(task.target_path)
        and task.target_path != PAGE_SCRIPT
    ]
    pages = [
        tid
        for tid, task in planned.items()
        if task.target_path.endswith(".html") or task.target_path == PAGE_SCRIPT
    ]
    # The other pages copy its header, menu and footer.
    home = [tid for tid in pages if planned[tid].target_path == "index.html"]
    for tid, task in tasks.items():
        if tid not in styles:
            task.dependencies = [d for d in task.dependencies or [] if d not in styles]
    for tid, task in planned.items():
        if tid in pages:
            needed = [*scripts, *home]
        elif tid in styles:
            needed = [*scripts, *pages]
        else:
            needed = scripts if is_test(task.target_path) else []
        for other in needed:
            _depend(tasks, tid, other)


# ── The finished files ────────────────────────────────────────────────────────


def is_migration(path: str) -> bool:
    """True for a file of the migration tool."""
    return bool(_TOOL_DIRS & set(PurePosixPath(path).parts[:-1]))


def first_migration(files: Iterable[str]) -> str:
    """Return the first file that changes the database, or "" when there is none."""
    found = (p for p in files if p.endswith(".py") and PurePosixPath(p).parent.name == "versions")
    return min((p for p in found if not p.endswith("__init__.py")), default="")


def has_migrations(files: Iterable[str]) -> bool:
    """True when migrations create the tables of this project."""
    return bool(first_migration(files))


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
            for node in parse_python(text).body:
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


def parse_python(text: str) -> ast.Module:
    """Return the syntax tree of *text*, empty when it cannot be read."""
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
    for node in _statements(parse_python(text).body):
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


def unwritten(files: Mapping[str, str], planned: Mapping[str, Task]) -> list[Problem]:
    """Return the planned files that are not there."""
    return [
        Problem(task.target_path, "the file was not written")
        for task in planned.values()
        if task.target_path and task.target_path not in files
    ]


def check_files(files: Mapping[str, str], planned: Mapping[str, Task]) -> list[Problem]:
    """Return what does not fit together. Nothing is run."""
    problems = unwritten(files, planned)
    modules = {_module(p): text for p, text in files.items() if p.endswith(".py")}
    packages = {m.rsplit(".", i)[0] for m in modules for i in range(1, m.count(".") + 1)}
    packages |= {_module(path) for path in files if path.endswith("/__init__.py")}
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
                    absent = _absent_file(module, names, modules, packages) if top in local else ""
                    problems.append(Problem(path, message, absent))

    if has_migrations(files) and MIGRATION_SETTINGS not in files:
        absent = MIGRATION_SETTINGS
        problems.append(
            Problem(first_migration(files), f"needs {absent}, which is missing", absent)
        )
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


def _absent_file(
    module: str, names: list[str], modules: Mapping[str, str], packages: set[str]
) -> str:
    """Return the file that would answer a failed import of a project module, or ""."""
    if module not in modules and module not in packages:
        return f"{module.replace('.', '/')}.py"
    if module in packages and not defined_names(modules.get(module, "")):
        # `from app.routers import auth`, where the package itself defines nothing.
        for name in names:
            if name != "*" and name.islower() and f"{module}.{name}" not in {*modules, *packages}:
                return f"{module.replace('.', '/')}/{name}.py"
    return ""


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
