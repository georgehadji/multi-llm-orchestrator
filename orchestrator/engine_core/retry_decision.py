"""Whether a task is written again. The review before a retry asks the same question."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .pipeline import PipelineContext

# Retries per task, so a task gets one attempt more. The unattended guard reads it too.
MAX_TASK_ATTEMPTS = 2
DEFAULT_QUALITY_THRESHOLD = 0.7


def threshold_of(ctx: PipelineContext, default: float = DEFAULT_QUALITY_THRESHOLD) -> float:
    """Return the task's own bar, so the retry gate and the final pass/fail agree."""
    return float(getattr(ctx.task, "acceptance_threshold", None) or default)


def why_no_retry(
    ctx: PipelineContext,
    *,
    max_attempts: int = MAX_TASK_ATTEMPTS,
    default_threshold: float = DEFAULT_QUALITY_THRESHOLD,
    write_reserve: Any = None,
) -> str:
    """Return why the current answer stays, or "" when the task should be written again."""
    # Website sections: their HTML and TSX trip the validators without being wrong.
    if (getattr(ctx.task, "target_path", "") or "").startswith("components/"):
        return "website section"
    if ctx.score >= threshold_of(ctx, default_threshold):
        return "good enough"
    if ctx.evaluation_failed and ctx.deterministic_check_passed:
        return "no score, and writing it again would not mend the scorer"
    if ctx.attempt >= max_attempts:
        return f"all {max_attempts} retries used"
    earlier = [attempt.score for attempt in ctx.attempt_history]
    if earlier and ctx.deterministic_check_passed and ctx.score <= max(earlier):
        return "the last retry made it no better"
    if write_reserve is not None and not write_reserve.allows_extra():
        return "the rest of the budget is needed for files that are not written yet"
    return ""
