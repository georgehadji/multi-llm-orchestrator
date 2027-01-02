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


_STOPS = {
    "budget_exhausted": "the budget ran out",
    "provider_error": "the model could not be reached",
    "no_permitted_model": "no permitted model is available",
}


def why_stopped(result: TaskResult) -> str:
    """Say why a task has no answer, in words for the user."""
    stop = str(result.metadata.get("stop_reason") or "")
    return _STOPS.get(stop, stop) or result.critique or "no reason given"


def was_scored(result: TaskResult) -> bool:
    """False when the score is only a placeholder: no answer, or no model scored it."""
    return bool((result.output or "").strip()) and "not_scored" not in result.metadata
