"""`write-files` — write a fixed list of files, for a program that calls the Orchestrator.

    write-files spec.json --output-dir ./out

The caller decides which files there are, so the run skips decomposition. The spec:

    {"description": "...", "success_criteria": "...", "language": "julia",
     "budget_usd": 0.5, "max_seconds": 1800,
     "files": [{"path": "map.jl", "prompt": "..."},
               {"path": "main.jl", "prompt": "...", "depends_on": ["map.jl"]}]}

The files go to the output directory, together with `write-files-report.json`: the cost,
and the score and status of each file. Exit codes: 0 every file was written, 1 the run
failed or a file is missing, 2 the spec is wrong. A written file has passed the checks of
the Orchestrator only if its status says so; the caller still has to test the program.

A run without a terminal needs ORCH_NO_CHECKPOINT_ACK=true (see unattended_guard).
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from ..assembler import assemble_project
from ..budget import Budget
from ..domain.task_factory import TaskFactory
from ..models import Task, TaskType
from ._path_utils import resolve_allowed_path

REPORT = "write-files-report.json"


def register(subparsers) -> None:
    """Register the 'write-files' subcommand arguments."""
    parser = subparsers.add_parser(
        "write-files", help="Write a fixed list of files from a JSON spec (for other programs)"
    )
    parser.add_argument("spec", help="JSON file with the description, budget and files")
    parser.add_argument("--output-dir", "-o", required=True, help="Where the files go")
    parser.set_defaults(func=execute)


def _number(spec: dict[str, Any], name: str, default: float | None = None) -> float:
    value = spec.get(name, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be above 0")
    return float(value)


def _tasks(spec: dict[str, Any]) -> dict[str, Task]:
    """Return one task per file of the spec, or raise ValueError."""
    files = spec.get("files")
    if not isinstance(files, list) or not files or not all(isinstance(f, dict) for f in files):
        raise ValueError("files must be a list of objects that is not empty")
    ids: dict[str, str] = {}
    for number, file in enumerate(files, 1):
        path = file.get("path")
        if not isinstance(path, str) or not path:
            raise ValueError("every file needs a path")
        absolute = PurePosixPath(path).is_absolute() or PureWindowsPath(path).drive
        if absolute or "\\" in path or ".." in PurePosixPath(path).parts:
            raise ValueError(f"{path} must be a relative path inside the output directory")
        if path in ids:
            raise ValueError(f"{path} is listed twice")
        if not isinstance(file.get("prompt"), str) or not file["prompt"].strip():
            raise ValueError(f"{path} needs a prompt")
        ids[path] = f"task_{number:03d}"
    tasks: dict[str, Task] = {}
    for file in files:
        needs = file.get("depends_on", [])
        if not isinstance(needs, list):
            raise ValueError(f"depends_on of {file['path']} must be a list")
        for other in needs:
            if other not in ids:
                raise ValueError(f"{file['path']} depends on {other}, which is not in files")
        task_id = ids[file["path"]]
        tasks[task_id] = TaskFactory.create(
            task_id,
            TaskType.CODE_GEN,
            file["prompt"],
            dependencies=[ids[other] for other in needs],
            target_path=file["path"],
            target_language=str(spec.get("language", "")),
        )
    return tasks


async def _write(
    spec: dict[str, Any], tasks: dict[str, Task], budget: Budget, out: Path
) -> dict[str, Any]:
    from ..cost import BudgetHierarchy
    from ..engine import Orchestrator

    # The caller's budget is the cap of the one run this process does.
    hierarchy = BudgetHierarchy(org_max_usd=budget.max_usd)
    async with Orchestrator(budget=budget, budget_hierarchy=hierarchy) as engine:
        state = await engine.run_project_with_tasks(
            spec["description"], spec["success_criteria"], tasks
        )
    written = assemble_project(state, out).files_written
    files = []
    for task in tasks.values():
        result = state.results.get(task.id)
        files.append(
            {
                "path": task.target_path,
                "written": task.target_path in written,
                "score": result.score if result else 0.0,
                "status": result.status.value if result else "missing",
            }
        )
    return {"cost_usd": round(budget.spent_usd, 6), "files": files}


def execute(args) -> None:
    """Write the files of the spec and exit with the code described above."""
    try:
        spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
        if not isinstance(spec, dict):
            raise ValueError("the spec must be a JSON object")
        for name in ("description", "success_criteria"):
            if not isinstance(spec.get(name), str) or not spec[name].strip():
                raise ValueError(f"{name} must be a text that is not empty")
        tasks = _tasks(spec)
        budget = Budget(
            max_usd=_number(spec, "budget_usd"),
            max_time_seconds=_number(spec, "max_seconds", 1800),
        )
        out = resolve_allowed_path(args.output_dir)
    except (OSError, ValueError) as exc:
        print(f"ERROR: {args.spec}: {exc}", file=sys.stderr)
        sys.exit(2)

    out.mkdir(parents=True, exist_ok=True)
    try:
        report = asyncio.run(_write(spec, tasks, budget, out))
    except Exception as exc:
        # The money is spent either way, so the caller must still learn how much.
        report = {"cost_usd": round(budget.spent_usd, 6), "files": [], "error": str(exc)}
        print(f"ERROR: {exc}", file=sys.stderr)
    (out / REPORT).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    complete = bool(report["files"]) and all(file["written"] for file in report["files"])
    sys.exit(0 if complete else 1)
