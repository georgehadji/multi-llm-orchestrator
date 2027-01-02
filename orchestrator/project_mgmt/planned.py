"""Write a planned project to disk: every file where the plan put it, ready to install."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..application.project_layout import (
    has_migrations,
    is_test,
    project_files,
    requirements,
    web_entry,
)
from ..application.project_settings import settings_of
from ..domain.project_commands import MIGRATE
from ..models import ProjectState
from ..safety.secure_execution import SecurePath
from .assembler import emit_docker_files

logger = logging.getLogger("orchestrator.project_mgmt.planned")


def write_planned_project(out: Path, state: ProjectState, delivery: Any = None) -> list[str]:
    """Write the project of *state* to *out*; return the written paths.

    *delivery* is the run's DeliveryReport; the README repeats what it found.
    """
    files = project_files(state)
    run, dev = requirements(files)
    entry = web_entry(files)
    files["requirements.txt"] = "\n".join(run) + "\n"
    files["requirements-dev.txt"] = "\n".join(["-r requirements.txt", *dev]) + "\n"
    files["README.md"] = _readme(state, files, entry, delivery)
    for path, text in files.items():
        SecurePath(out, path)  # raises for a path outside the project
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    written = list(files)
    if entry:
        serve = f"uvicorn {entry} --host 0.0.0.0 --port 8000"
        if has_migrations(files):
            serve = f"sh -c '{MIGRATE} && exec {serve}'"
        written += emit_docker_files(out, serve)
    logger.info("Wrote the project: %d files", len(written))
    return written


def _readme(state: ProjectState, files: dict[str, str], entry: str, delivery: Any) -> str:
    title = next(filter(None, map(str.strip, state.project_description.splitlines())), "Project")
    steps = [
        "python -m venv .venv",
        ".venv\\Scripts\\activate      (Windows; elsewhere: source .venv/bin/activate)",
        "pip install -r requirements.txt",
    ]
    if has_migrations(files):
        steps.append(f"{MIGRATE}      (creates or updates the database tables)")
    if entry:
        steps.append(f"uvicorn {entry}")
    lines = [f"# {title[:100]}", ""]
    if delivery is not None and not delivery.ok:
        lines += ["**This project is not finished.** See the checks at the end.", ""]
    lines += ["## Run", "", "```", *steps, "```", ""]
    if not entry and any("fastapi" in text for text in files.values()):
        lines += ["There is no start command: the file that creates the server is missing.", ""]
    if entry:
        lines += ["The API is then on http://127.0.0.1:8000, its documentation on /docs.", ""]
    lines += _settings(files)
    if any(is_test(path) for path in files):
        lines += ["## Test", "", "```", "pip install -r requirements-dev.txt"]
        lines += ["python -m pytest", "```", ""]
    if delivery is not None:
        lines += ["## Checks after the build", "", *(f"- {x}" for x in delivery.lines()), ""]
    lines += [f"Build status: {state.status.value}. Details are in summary.json.", ""]
    return "\n".join(lines)


def _settings(files: dict[str, str]) -> list[str]:
    """List the environment variables that the project reads, secrets first."""
    settings = settings_of(files)
    if not settings:
        return []
    where = "environment variables"
    if any("env_file" in text or "load_dotenv" in text for text in files.values()):
        where += ", or in a file named .env"
    lines = ["## Settings", "", f"Set these as {where}.", ""]
    lines += ["| Name | Default | |", "|---|---|---|"]
    for setting in sorted(settings, key=lambda s: not s.secret):
        default = f"`{setting.default.replace('|', chr(92) + '|')}`" if setting.default else "none"
        note = "**Set your own before going live.**" if setting.secret else ""
        lines.append(f"| `{setting.name}` | {default} | {note} |")
    return [*lines, ""]
