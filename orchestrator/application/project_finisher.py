"""Make the files of a planned project fit together, and say whether the project works.

Runs after the tasks. It checks the files against each other, tries the project out in
Docker when that is possible, and lets the author of a file fix what is wrong with it.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from ..domain.ports import ProjectProbePort, ProjectProbeResult
from ..domain.pypi_names import imported_names
from ..domain.upstream_context import with_upstream_context
from ..models import ProjectState, Task, TaskResult, TaskStatus, TaskType
from .plan_check import missing_parts
from .project_layout import (
    Problem,
    add_writer,
    check_files,
    defined_names,
    first_migration,
    is_test,
    project_files,
    requirements,
    web_entry,
)
from .project_settings import unsafe_settings
from .web_project import (
    blame,
    check_web_files,
    exports_list,
    is_web,
    lost_packages,
    pages,
    settings_files,
    test_files,
    type_errors,
    web_stack,
)

logger = logging.getLogger("orchestrator.application.project_finisher")

MAX_ROUNDS = 3
_FRAME = re.compile(r'(?:File "/tmp/project/|^)([\w./-]+\.py)(?:", line |:)\d+', re.M)

_NO_PACKAGE = re.compile(r"No matching distribution found for ([\w.-]+)")


@dataclass
class DeliveryReport:
    """Whether the finished project works, and how far that was tried."""

    problems: list[str] = field(default_factory=list)
    probe: ProjectProbeResult | None = None
    entry: str = ""
    unpaid: list[str] = field(default_factory=list)
    """Files that were not written because the budget ran out."""
    budget_usd: float = 0.0

    @property
    def ok(self) -> bool:
        """False when something is known to be broken."""
        return not self.problems

    def lines(self) -> list[str]:
        """Return the report as text, one finding per line."""
        if self.probe is None and self.problems:
            tried = ["Not installed, started or tested: files are missing or do not fit together."]
        elif self.probe is None:
            tried = ["Not installed, started or tested: that needs Docker."]
        elif self.probe.installed is None:
            tried = [f"Not started or tested: the install was cut short: {self.probe.error}"]
        else:
            words = {True: "yes", False: "NO", None: "not tried"}
            tried = [
                f"Installs: {words[self.probe.installed]}",
                *(
                    [f"Migrations run on an empty database: {words[self.probe.migrated]}"]
                    if self.probe.migrated is not None
                    else []
                ),
                *([f"Builds: {words[self.probe.built]}"] if self.probe.built is not None else []),
                f"Starts: {words[self.probe.started]}",
                f"Tests: {self.probe.tests_summary or 'not run'}",
            ]
        if self.unpaid:
            tried.insert(
                0,
                f"The budget of ${self.budget_usd:.2f} ran out before these files were written: "
                f"{', '.join(self.unpaid)}. A new run needs a higher budget.",
            )
        return [*tried, *(f"Problem: {problem}" for problem in self.problems)]

    def to_dict(self) -> dict[str, Any]:
        """Return the report for summary.json."""
        return {
            "ok": self.ok,
            "entry": self.entry,
            "problems": self.problems,
            "not_written_for_lack_of_budget": self.unpaid,
            "probe": dataclasses.asdict(self.probe) if self.probe else None,
        }


class ProjectFinisher:
    """Checks a planned project and has its broken files repaired, within the budget."""

    def __init__(
        self,
        execute_task: Callable[[Task], Awaitable[TaskResult]],
        budget: Any,
        probe: ProjectProbePort | None = None,
    ) -> None:
        self._execute_task = execute_task
        self._budget = budget
        self._probe = probe

    async def finish(self, state: ProjectState) -> DeliveryReport:
        """Repair *state*'s results in place where needed; return what is left."""
        best: tuple[int, dict[str, TaskResult]] | None = None
        seen: set[frozenset[Problem]] = set()
        wanted_before: set[str] = set()
        for round_number in range(MAX_ROUNDS + 1):
            problems, probe = await self._look(state)
            if best is None or len(problems) < best[0]:
                best = len(problems), dict(state.results)
            if not problems or round_number == MAX_ROUNDS:
                break
            logger.warning(
                "The project does not fit together (round %d): %s",
                round_number + 1,
                "; ".join(map(str, problems[:10])),
            )
            added = await self._write_missing(state, problems, wanted_before)
            wanted_before = {problem.missing for problem in problems} - {""}
            if added:
                continue
            if frozenset(problems) in seen:
                logger.warning("The last repair changed nothing, so no more money is spent")
                break
            seen.add(frozenset(problems))
            if not await self._repair(state, problems):
                break
        if best is not None and len(problems) > best[0]:
            state.results.update(best[1])
            problems, probe = await self._look(state)
        files = project_files(state)
        absent = missing_parts(files, f"{state.project_description}\n{state.success_criteria}")
        return DeliveryReport(
            problems=[*map(str, problems), *absent],
            probe=probe,
            entry=web_entry(files),
            unpaid=[
                task.target_path
                for tid, task in _writers(state).items()
                if (result := state.results.get(tid)) is not None
                and not (result.output or "").strip()
                and result.metadata.get("stop_reason") == "budget_exhausted"
            ],
            budget_usd=float(self._budget.max_usd),
        )

    async def _look(self, state: ProjectState) -> tuple[list[Problem], ProjectProbeResult | None]:
        files = project_files(state)
        if is_web(files):
            return await self._try_web(state, files)
        problems, probe = await self._try(state, files)
        return [*problems, *unsafe_settings(files)], probe

    async def _try_web(
        self, state: ProjectState, files: dict[str, str]
    ) -> tuple[list[Problem], ProjectProbeResult | None]:
        stack = web_stack(state.project_description)
        problems = check_web_files(files, _writers(state), stack)
        if problems or self._probe is None:
            return problems, None
        whole = {**settings_files(files, stack), **files}
        try:
            probe = await self._probe.try_out_web(whole, pages(files), bool(test_files(files)))
        except Exception as exc:
            logger.warning("The project could not be tried out: %s", exc)
            return [], None
        if probe is None or probe.installed is None:
            return [], probe
        said = ""
        if not probe.installed:
            wrong = lost_packages(probe.error, files)
            if wrong:
                return wrong, probe
            said = "the packages cannot be installed"
        elif probe.built is False:
            wrong = type_errors(probe.error, files)
            if wrong:
                return wrong, probe
            said = "the project does not build"
        elif probe.started is False:
            said = "the server does not show every page"
        elif probe.tests_ok is False:
            said = f"tests fail ({probe.tests_summary})"
        if not said:
            return [], probe
        return [Problem(blame(probe.error, files), f"{said}:\n{probe.error}")], probe

    async def _try(
        self, state: ProjectState, files: dict[str, str]
    ) -> tuple[list[Problem], ProjectProbeResult | None]:
        problems = check_files(files, _writers(state))
        if problems or self._probe is None:
            return problems, None
        run, dev = requirements(files)
        entry = web_entry(files)
        try:
            probe = await self._probe.try_out(files, run, entry, dev)
        except Exception as exc:
            logger.warning("The project could not be tried out: %s", exc)
            return [], None
        if probe is None or probe.installed is None:
            return [], probe
        if not probe.installed:
            wrong = _not_on_pypi(probe.error, files)
            return (
                wrong or [Problem("", f"the libraries cannot be installed: {probe.error}")],
                probe,
            )
        if probe.migrated is False:
            path = _blame(probe.error, files) or first_migration(files)
            return [Problem(path, f"the migrations do not work:\n{probe.error}")], probe
        if probe.started is False:
            main = entry.split(":")[0].replace(".", "/") + ".py"
            path = _blame(probe.error, files) or main
            return [Problem(path, f"the server does not start:\n{probe.error}")], probe
        if probe.tests_ok is False:
            path = _blame(probe.error, files)
            return [Problem(path, f"tests fail ({probe.tests_summary}):\n{probe.error}")], probe
        return [], probe

    async def _write_missing(
        self, state: ProjectState, problems: list[Problem], wanted_before: set[str]
    ) -> bool:
        """Write the files that the plan forgot. True when one was written.

        One file that imports a missing one has most likely misnamed it, and is repaired
        first. Two that agree on the name, or a repair that kept it, show a real gap.
        """
        importers: dict[str, list[str]] = {}
        for problem in problems:
            if problem.missing and problem.path not in importers.setdefault(problem.missing, []):
                importers[problem.missing].append(problem.path)
        planned = {task.target_path for task in state.tasks.values()}
        written = False
        for path, users in importers.items():
            # Only an import can misname its file; a tool's settings file has one name.
            unsure = (
                path.endswith((".py", ".ts", ".tsx"))
                and len(users) < 2
                and path not in wanted_before
            )
            if path in planned or unsure:
                continue
            if self._budget.remaining_usd <= 0 or not self._budget.time_remaining():
                logger.warning("No budget or time left to write %s", path)
                break
            logger.warning("The plan left out %s, so it is written now", path)
            files = project_files(state)
            tid = add_writer(state.tasks, path, {user: files.get(user, "") for user in users})
            result = await self._execute_task(state.tasks[tid])
            if not (result.output or "").strip():
                del state.tasks[tid]  # the import that fails is reported already
                continue
            state.execution_order.insert(0, tid)
            state.results[tid] = result
            written = True
        return written

    async def _repair(self, state: ProjectState, problems: list[Problem]) -> bool:
        """Let the writer of each broken file write it again. False when nothing was done."""
        writers = {task.target_path: tid for tid, task in _writers(state).items()}
        by_path: dict[str, list[str]] = {}
        for problem in problems:
            if problem.path in writers:
                by_path.setdefault(problem.path, []).append(problem.message)
        order = {tid: n for n, tid in enumerate(state.execution_order)}
        repaired = False
        files_before = project_files(state)
        for path in sorted(by_path, key=lambda p: order.get(writers[p], 0)):
            if self._budget.remaining_usd <= 0 or not self._budget.time_remaining():
                logger.warning("No budget or time left to repair %s", path)
                break
            tid = writers[path]
            files = project_files(state)
            messages = by_path[path]
            if repaired:
                # An earlier repair of this round may have solved it: a file that
                # imports from a broken one looks broken itself.
                # A finding of the compiler or of a run is not seen again here, and stays.
                now = _static_problems(state, files)
                before = _static_problems(state, files_before)
                solved = {p.message for p in before if p.path == path}
                messages = [m for m in messages if m not in solved] + [
                    problem.message for problem in now if problem.path == path
                ]
                if not messages:
                    continue
            task = with_upstream_context(copy.copy(state.tasks[tid]), state.tasks, state.results)
            task.revision_context = (
                f"The file {path} is written, but the project does not work with it:\n- "
                + "\n- ".join(messages)
                + f"\n\nWhat the project's files define:\n{_contents(files)}\n\n"
                f"The file as it is now:\n```\n{files.get(path, '')}```\n\n"
                "Return the whole corrected file. Change only what these problems need."
            )
            old = state.results.get(tid)
            new = await self._execute_task(task)
            if old is not None:
                new.cost_usd += old.cost_usd
                if new.status == TaskStatus.FAILED or not new.output.strip():
                    old.cost_usd = new.cost_usd
                    continue
            state.results[tid] = new
            repaired = True
        return repaired


def _static_problems(state: ProjectState, files: dict[str, str]) -> list[Problem]:
    """Return what can be seen without running anything."""
    if is_web(files):
        return check_web_files(files, _writers(state), web_stack(state.project_description))
    return [*check_files(files, _writers(state)), *unsafe_settings(files)]


def _writers(state: ProjectState) -> dict[str, Task]:
    """Return the task that wrote each planned file last."""
    last = {
        task.target_path: tid
        for tid in state.execution_order or list(state.tasks)
        if (task := state.tasks.get(tid)) and task.type == TaskType.CODE_GEN and task.target_path
    }
    return {tid: state.tasks[tid] for tid in last.values()}


def _blame(log: str, files: dict[str, str]) -> str:
    """Return the project file nearest to the error, application code before tests."""
    seen = [path.removeprefix("./") for path in _FRAME.findall(log)]
    known = [path for path in seen if files.get(path)]
    return next((p for p in reversed(known) if not is_test(p)), known[-1] if known else "")


def _not_on_pypi(log: str, files: dict[str, str]) -> list[Problem]:
    """Return the files that import a package which pip does not find."""
    lost = {name.lower() for name in _NO_PACKAGE.findall(log)}
    return [
        Problem(path, f"imports {name}, which is neither on PyPI nor a file of this project")
        for path, text in files.items()
        if path.endswith(".py")
        for name in sorted(imported_names(text))
        if name.lower() in lost
    ]


def _contents(files: dict[str, str]) -> str:
    """List the public names of each Python file."""
    if is_web(files):
        return exports_list(files)
    lines = []
    for path, text in files.items():
        if path.endswith(".py") and text.strip():
            names = sorted(n for n in defined_names(text) or () if not n.startswith("_"))
            lines.append(f"- {path}: {', '.join(names[:40])}")
    return "\n".join(lines)
