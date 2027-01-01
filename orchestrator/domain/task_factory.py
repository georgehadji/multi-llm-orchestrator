"""
orchestrator/task_factory.py
────────────────────────────
Factory for creating Task instances with task-type-appropriate defaults.

Extracted from Task.__post_init__ per T1-D of the Architecture Enhancement Plan.
Keeps models.py as pure data (no behavioral methods).

Rules:
  - No I/O, no asyncio, no engine imports.
  - All constants (DEFAULT_THRESHOLDS, MAX_OUTPUT_TOKENS) live here, not in models.py.
  - Call sites use TaskFactory.create() instead of Task() directly.
"""

from __future__ import annotations

from typing import Any

from ..models import MODEL_MAX_TOKENS, Model, Task, TaskType

# What the decomposition prompts offer. A failure rejects the output and costs a
# retry, so these two only fail when the written file would be broken. `pytest` and
# `ruff` also fail for good files that need their project, so they are not offered.
OFFERED_VALIDATORS: dict[str, str] = {
    "python_syntax": "the task writes one Python file",
    "json_schema": "the whole output must be one valid JSON document",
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
# Type-specific defaults (previously living in Task.__post_init__)
# ---------------------------------------------------------------------------
_DEFAULT_THRESHOLDS: dict[TaskType, float] = {
    TaskType.DATA_EXTRACT: 0.90,
    TaskType.SUMMARIZE: 0.80,
    TaskType.CODE_GEN: 0.85,
    TaskType.CODE_REVIEW: 0.75,
    TaskType.REASONING: 0.90,
    TaskType.WRITING: 0.80,
    TaskType.EVALUATE: 0.80,
}

_MAX_OUTPUT_TOKENS: dict[TaskType, int] = {
    TaskType.CODE_GEN: 8192,
    TaskType.CODE_REVIEW: 4096,
    TaskType.REASONING: 4096,
    TaskType.WRITING: 4096,
    TaskType.DATA_EXTRACT: 2048,
    TaskType.EVALUATE: 2048,
}

_DEFAULT_ACCEPTANCE_THRESHOLD = 0.85
_DEFAULT_MAX_OUTPUT_TOKENS = 1500


def max_output_tokens(task_type: TaskType) -> int:
    """Return the output limit for a task of this type, never less than the default."""
    return max(_MAX_OUTPUT_TOKENS.get(task_type, 0), _DEFAULT_MAX_OUTPUT_TOKENS)


def call_output_tokens(task: Task, model: Model) -> int:
    """Return the output limit to ask *model* for: the task's, within the model's own."""
    return min(task.max_output_tokens, MODEL_MAX_TOKENS.get(model, task.max_output_tokens))


def _max_iterations(task_type: TaskType) -> int:
    if task_type == TaskType.CODE_GEN:
        return 3
    if task_type == TaskType.CODE_REVIEW:
        return 4
    if task_type == TaskType.REASONING:
        return 3
    return 2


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
            acceptance_threshold=_DEFAULT_THRESHOLDS.get(task_type, _DEFAULT_ACCEPTANCE_THRESHOLD),
            max_iterations=_max_iterations(task_type),
            max_output_tokens=max_output_tokens(task_type),
            hard_validators=hard_validators if hard_validators is not None else [],
            target_path=target_path,
            module_name=module_name,
            tech_context=tech_context,
            target_language=target_language,
        )
