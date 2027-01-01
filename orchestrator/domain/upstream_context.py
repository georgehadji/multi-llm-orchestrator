"""Give a task the outputs of the tasks it depends on."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping
from typing import Any

from ..models import Task, TaskStatus, TaskType

# Shared by all dependencies of one task, so a wide fan-in cannot flood the prompt.
MAX_UPSTREAM_CHARS = 40_000
_NEW_CODE = re.compile(r"^=======\n(.*?)\n?^>>>>>>> REPLACE", re.DOTALL | re.MULTILINE)


def with_upstream_context(
    task: Task, tasks: Mapping[str, Task], results: Mapping[str, Any]
) -> Task:
    """Return *task* with the outputs of its direct dependencies added to ``context``.

    Always returns a copy, so nothing that one run adds is saved: a resumed run would
    add the outputs twice, or go back to the model that a retry had switched to.
    """
    task = copy.copy(task)
    outputs: dict[str, str] = {}
    dependencies: list[Any] = list(task.dependencies or [])
    for dep in dependencies:
        if not isinstance(dep, str):
            continue  # malformed answer of the decomposer
        result = results.get(dep)
        if getattr(result, "status", TaskStatus.FAILED) == TaskStatus.FAILED:
            continue
        text = (getattr(result, "output", "") or "").strip()
        if dep in tasks and tasks[dep].type == TaskType.MODIFY_FILE:
            # The edit markers would invite the model to repeat an applied edit.
            text = "\n\n".join(_NEW_CODE.findall(text)) or text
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

    parts = [str(task.context)] if task.context else []
    for dep, text in outputs.items():
        path = tasks[dep].target_path if dep in tasks else ""
        name = f"{dep} ({path})" if path else dep
        cut = len(text) - limits[dep]
        end = f"\n[Cut here, {cut} more characters]" if cut else ""
        parts.append(
            f"Output of the finished task {name}. Build on it, do not repeat it:\n"
            f"{text[:limits[dep]]}{end}"
        )
    task.context = "\n\n".join(parts)
    return task
