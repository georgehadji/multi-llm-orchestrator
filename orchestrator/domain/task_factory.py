"""
orchestrator/task_factory.py
────────────────────────────
Factory for creating Task instances with task-type-appropriate defaults.

Extracted from Task.__post_init__ per T1-D of the Architecture Enhancement Plan.
Keeps models.py as pure data (no behavioral methods).

Rules:
  - No I/O, no asyncio, no engine imports.
  - Thresholds and output limits come from config/thresholds.json and config/limits.json,
    read on first use through models.DEFAULT_THRESHOLDS and models.MAX_OUTPUT_TOKENS.
  - Call sites use TaskFactory.create() instead of Task() directly.
"""

from __future__ import annotations

from typing import Any

from .. import models
from ..constants import DEFAULT_MAX_TOKENS
from ..models import Task, TaskType, get_max_iterations

# What the decomposition prompts offer. A failure rejects the output and costs a
# retry, so these two only fail when the written file would be broken. `pytest` and
# `ruff` also fail for good files that need their project, so they are not offered.
OFFERED_VALIDATORS: dict[str, str] = {
    "python_syntax": "the task writes one Python file",
    "json_schema": "the task writes one .json file",
}
VALIDATOR_INSTRUCTION = "Checks that reject the output when they fail. Use only: " + "; ".join(
    f'"{name}" when {when}' for name, when in OFFERED_VALIDATORS.items()
)


def offered_validators(names: Any, task_type: TaskType) -> list[str]:
    """Return the offered validators among the *names* that a model chose for a task."""
    if not isinstance(names, list):
        return []
    # A code review is prose, which the Python check would always reject.
    return [
        name
        for name in OFFERED_VALIDATORS
        if name in names and (name != "python_syntax" or task_type == TaskType.CODE_GEN)
    ]


# ---------------------------------------------------------------------------
# Fallback for a task type that thresholds.json does not list
# ---------------------------------------------------------------------------
_DEFAULT_ACCEPTANCE_THRESHOLD = 0.85


def max_output_tokens(task_type: TaskType) -> int:
    """Return the output limit for a task of this type, never less than the default."""
    limit: int = models.MAX_OUTPUT_TOKENS.get(task_type, 0)
    return max(limit, DEFAULT_MAX_TOKENS)


class TaskFactory:
    """
    Factory that creates Task instances with task-type-appropriate defaults.

    Use instead of instantiating Task() directly so that acceptance thresholds,
    iteration counts, and token limits are set correctly for each task type.
    """

    @staticmethod
    def create(
        id: str,  # noqa: A002
        task_type: TaskType,
        prompt: str,
        *,
        context: str = "",
        dependencies: list[str] | None = None,
        hard_validators: list[str] | None = None,
        target_path: str = "",
        module_name: str = "",
        tech_context: str = "",
        target_language: str = "",
    ) -> Task:
        """
        Create a Task with defaults computed from task_type.

        All keyword-only arguments mirror Task dataclass fields.
        Mutable defaults (dependencies, hard_validators) are safely handled.
        """
        return Task(
            id=id,
            type=task_type,
            prompt=prompt,
            context=context,
            dependencies=dependencies if dependencies is not None else [],
            acceptance_threshold=models.DEFAULT_THRESHOLDS.get(
                task_type, _DEFAULT_ACCEPTANCE_THRESHOLD
            ),
            max_iterations=get_max_iterations(task_type),
            max_output_tokens=max_output_tokens(task_type),
            hard_validators=hard_validators if hard_validators is not None else [],
            target_path=target_path,
            module_name=module_name,
            tech_context=tech_context,
            target_language=target_language,
        )
