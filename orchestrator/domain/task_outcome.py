"""What a finished task's result means for the run."""

from __future__ import annotations

from ..models import TaskResult, TaskStatus


def stopped_by_budget(result: TaskResult) -> bool:
    """Return True for a weak answer whose retry could not be paid for.

    More budget can improve it, so the run stays resumable.
    """
    return (
        result.status == TaskStatus.DEGRADED
        and result.metadata.get("stop_reason") == "budget_exhausted"
    )
