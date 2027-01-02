"""Is a plan whole? Checked before any file is written, because every file costs money.

A model can run out of room in the middle of its plan. What is left of it can look fine,
and builds a project that cannot work.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Collection, Mapping
from pathlib import PurePosixPath

from ..crosscutting.paths import cache_root
from ..models import Task
from .project_layout import is_test
from .web_kinds import WebKind

logger = logging.getLogger("orchestrator.application.plan_check")

_KEPT_ANSWERS = 20
_WANTS_TESTS = re.compile(
    r"\b(?:unit|integration|automated|api) tests?\b|\btests? (?:cover|for|pass|suite)|\bpytest\b"
)
_NO_TESTS = re.compile(r"\b(?:no|without|skip)(?: \w+)? tests?\b")


def missing_parts(paths: Collection[str], request: str, web: WebKind | None = None) -> list[str]:
    """Return what the project asks for by name and no file in *paths* provides."""
    text = request.lower()
    no_tests = "no file holds the tests that the project asks for"
    wants_tests = _WANTS_TESTS.search(text) and not _NO_TESTS.search(text)
    if web is not None:
        # Each kind knows how its test files are named.
        return [
            *web.missing(paths),
            *([no_tests] if wants_tests and not web.has_tests(paths) else []),
        ]
    names = [PurePosixPath(path) for path in paths]
    missing = []
    if "fastapi" in text and not any(path.name == "main.py" for path in names):
        missing.append("no file creates the server (app/main.py)")
    if wants_tests and not any(
        is_test(str(path)) and path.name.startswith("test_") for path in names
    ):
        missing.append(no_tests)
    if "alembic" in text and not any(
        path.suffix == ".py" and "versions" in path.parts for path in names
    ):
        missing.append("no file holds the first migration (migrations/versions/)")
    return missing


def plan_gaps(
    tasks: Mapping[str, Task], request: str = "", web: WebKind | None = None
) -> list[str]:
    """Return why this plan cannot build the project. *request* is set for a file plan."""
    gaps = [
        f"task {tid} depends on {dep}, which is not in the plan"
        for tid, task in tasks.items()
        for dep in task.dependencies or []
        if isinstance(dep, str) and dep not in tasks
    ]
    paths = [task.target_path for task in tasks.values() if task.target_path]
    if web is not None:
        gaps += missing_parts(paths, request, web)
    elif request and any(path.endswith(".py") for path in paths):
        gaps += missing_parts(paths, request)
    return gaps


def save_plan_answer(text: str, model: str, finish_reason: str = "") -> None:
    """Keep the planner's own words, so that a bad plan can be explained afterwards."""
    folder = cache_root() / "plans"
    # One look at the clock: with two, the second can change in between, and the names missort.
    seconds, fraction = divmod(time.time_ns(), 1_000_000_000)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(seconds))
    name = f"{stamp}-{fraction:09d}.txt"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / name).write_text(
            f"model: {model}\nfinish_reason: {finish_reason}\n\n{text}", encoding="utf-8"
        )
        for old in sorted(folder.glob("*.txt"))[:-_KEPT_ANSWERS]:
            old.unlink()
    except OSError as exc:
        logger.warning("The planner's answer was not saved: %s", exc)
        return
    logger.info("The planner's answer is saved in %s", folder / name)
