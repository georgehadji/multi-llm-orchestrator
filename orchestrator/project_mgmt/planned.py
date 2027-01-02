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
from ..application.project_services import needed_services
from ..application.project_settings import settings_of
from ..application.static_site import StaticSite
from ..application.web_kinds import WebKind, kind_of_files
from ..domain.project_commands import MIGRATE, PAGE_SCRIPT, SERVE_SITE, TEST_SITE
from ..domain.project_services import start_command
from ..models import ProjectState
from ..safety.secure_execution import SecurePath
from .assembler import emit_docker_files

logger = logging.getLogger("orchestrator.project_mgmt.planned")


def write_planned_project(out: Path, state: ProjectState, delivery: Any = None) -> list[str]:
    """Write the project of *state* to *out*; return the written paths.

    *delivery* is the run's DeliveryReport; the README repeats what it found.
    """
    files, entry = project_files(state), ""
    web = kind_of_files(files, state.project_description)
    if web is not None:
        files = {**web.settings(files), **getattr(delivery, "made", {}), **files}
        files["README.md"] = _web_readme(state, files, delivery, web)
    else:
        run, dev = requirements(files)
        entry = web_entry(files)
        files["requirements.txt"] = "\n".join(run) + "\n"
        files["requirements-dev.txt"] = "\n".join(["-r requirements.txt", *dev]) + "\n"
        files["README.md"] = _readme(state, files, entry, delivery)
    for path, text in files.items():
        SecurePath(out, path)  # raises for a path outside the project
        target = out / path
        target.parent.mkdir(parents=True, exist_ok=True)
        # The same line endings on every computer, as the project's own scripts write them.
        target.write_text(text, encoding="utf-8", newline="\n")
    written = list(files)
    if entry:
        serve = f"uvicorn {entry} --host 0.0.0.0 --port 8000"
        if has_migrations(files):
            serve = f"sh -c '{MIGRATE} && exec {serve}'"
        written += emit_docker_files(out, serve)
    logger.info("Wrote the project: %d files", len(written))
    return written


def _heading(state: ProjectState, delivery: Any) -> list[str]:
    title = next(filter(None, map(str.strip, state.project_description.splitlines())), "Project")
    lines = [f"# {title[:100]}", ""]
    if delivery is not None and not delivery.ok:
        lines += ["**This project is not finished.** See the checks at the end.", ""]
    return lines


def _ending(state: ProjectState, delivery: Any) -> list[str]:
    lines = []
    if delivery is not None:
        lines += ["## Checks after the build", "", *(f"- {x}" for x in delivery.lines()), ""]
    return [*lines, f"Build status: {state.status.value}. Details are in summary.json.", ""]


def _web_readme(state: ProjectState, files: dict[str, str], delivery: Any, web: WebKind) -> str:
    if isinstance(web, StaticSite):
        lines = [*_heading(state, delivery), "## Run", "", "```", SERVE_SITE, "```", ""]
        lines += ["The website is then on http://localhost:8000. Opening the files directly does"]
        lines += ["not work, because browsers load its scripts only from a web server.", ""]
        lines += ["To publish it, copy the folder to any web host. There is nothing to build.", ""]
        if PAGE_SCRIPT in files:
            lines += [
                "## Change the data",
                "",
                "Edit the files in data/, then run this to write the",
            ]
            lines += ["pages again. It needs Node.js 22 or later.", ""]
            lines += ["```", f"node {PAGE_SCRIPT}", "```", ""]
        if web.has_tests(files):
            lines += ["## Test", "", "Needs Node.js 22 or later.", "", "```", TEST_SITE, "```", ""]
        return "\n".join([*lines, *_ending(state, delivery)])
    lines = [*_heading(state, delivery), "Needs Node.js 20.9 or later.", "", "## Run", ""]
    lines += ["```", "npm install", "npm run dev", "```", ""]
    lines += ["The website is then on http://localhost:3000.", ""]
    lines += ["## Run in production", "", "```", "npm run build", "npm start", "```", ""]
    if web.has_tests(files):
        lines += ["## Test", "", "```", "npm test", "```", ""]
    return "\n".join([*lines, *_ending(state, delivery)])


def _readme(state: ProjectState, files: dict[str, str], entry: str, delivery: Any) -> str:
    steps = [
        "python -m venv .venv",
        ".venv\\Scripts\\activate      (Windows; elsewhere: source .venv/bin/activate)",
        "pip install -r requirements.txt",
    ]
    services = needed_services(files)
    for service in services:
        if command := start_command(service):
            steps.append(f"{command}      (starts {service.label})")
    if has_migrations(files):
        steps.append(f"{MIGRATE}      (creates or updates the database tables)")
    if entry:
        steps.append(f"uvicorn {entry}")
    lines = _heading(state, delivery)
    lines += ["## Run", "", "```", *steps, "```", ""]
    by_hand = [service.label for service in services if not start_command(service)]
    if by_hand:
        lines += [f"Before you start it, {' and '.join(by_hand)} must be running.", ""]
    if not entry and any("fastapi" in text for text in files.values()):
        lines += ["There is no start command: the file that creates the server is missing.", ""]
    if entry:
        lines += ["The API is then on http://127.0.0.1:8000, its documentation on /docs.", ""]
    lines += _settings(files)
    if any(is_test(path) for path in files):
        lines += ["## Test", "", "```", "pip install -r requirements-dev.txt"]
        lines += ["python -m pytest", "```", ""]
    return "\n".join([*lines, *_ending(state, delivery)])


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
