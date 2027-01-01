"""Give a task the outputs of the tasks it depends on."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from ..models import Task, TaskStatus

# Shared by all dependencies of one task, so a wide fan-in cannot flood the prompt.
MAX_UPSTREAM_CHARS = 40_000


def with_upstream_context(
    task: Task, tasks: Mapping[str, Task], results: Mapping[str, Any]
) -> Task:
    """Return *task* with the outputs of its direct dependencies added to ``context``.

    Returns a copy, so the saved task keeps its own context and a resumed run does not
    add the same outputs twice.
    """
    outputs: dict[str, str] = {}
    for dep in task.dependencies:
        result = results.get(dep)
        if getattr(result, "status", TaskStatus.FAILED) == TaskStatus.FAILED:
            continue
        text = (getattr(result, "output", "") or "").strip()
        if text:
            outputs[dep] = text
    if not outputs:
        return task

    # Shortest first, so what a short output does not use goes to the longer ones.
    budget = MAX_UPSTREAM_CHARS
    limits: dict[str, int] = {}
    for dep in sorted(outputs, key=lambda d: len(outputs[d])):
        limits[dep] = min(len(outputs[dep]), budget // (len(outputs) - len(limits)))
        budget -= limits[dep]

    parts = [task.context] if task.context else []
    for dep, text in outputs.items():
        path = tasks[dep].target_path if dep in tasks else ""
        name = f"{dep} ({path})" if path else dep
        cut = len(text) - limits[dep]
        end = f"\n[Cut here, {cut} more characters]" if cut else ""
        parts.append(
            f"Output of the finished task {name}. Build on it, do not repeat it:\n"
            f"{text[:limits[dep]]}{end}"
        )
    return dataclasses.replace(task, context="\n\n".join(parts))
