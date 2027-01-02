"""
Resume from checkpoint — restores budget and executes remaining tasks.

P3-3 of REFACTORING_PLAN_V7.md — extracted from engine._resume_project.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from ..domain.task_outcome import stopped_by_budget
from ..domain.upstream_context import with_upstream_context
from ..models import ProjectState, ProjectStatus, TaskResult, TaskStatus

logger = logging.getLogger(__name__)


def _quality(result: TaskResult) -> tuple[bool, bool, float]:
    return (
        result.status != TaskStatus.FAILED,
        result.deterministic_check_passed,
        result.score,
    )


class ResumptionService:
    """Resumes a partially-completed project from a saved :class:`ProjectState`.

    Dependencies are injected so the service remains independently testable:

    - ``budget``:  the live :class:`~orchestrator.budget.Budget` instance;
      mutated in-place to restore persisted spend.
    - ``results``:  the live results dict; populated from the checkpoint
      and updated as remaining tasks complete.
    - ``execute_task_fn``:  ``async (task, policy) -> TaskResult`` — usually
      ``Orchestrator._execute_task``.
    - ``determine_final_status_fn``:  ``(state) -> ProjectStatus`` — usually
      ``Orchestrator._determine_final_status``.
    """

    def __init__(
        self,
        budget: Any,
        results: dict,  # type: ignore[type-arg]
        execute_task_fn: Callable,  # type: ignore[type-arg]
        determine_final_status_fn: Callable,  # type: ignore[type-arg]
    ) -> None:
        self._budget = budget
        self._results = results
        self._execute_task = execute_task_fn
        self._determine_final_status = determine_final_status_fn

    async def resume(self, state: ProjectState) -> ProjectState:
        """Resume execution from *state*, return the updated state."""
        self._restore_budget(state)
        import dataclasses as _dc

        # The live Budget now holds the saved spend and is what this run charges;
        # keep it on the state so the saved state and final status see real spend.
        if state.budget is not None:
            state = _dc.replace(state, budget=self._budget)
        self._results.update(state.results)

        remaining = [
            tid
            for tid in state.execution_order
            if tid not in self._results
            or self._results[tid].status in (TaskStatus.PENDING, TaskStatus.FAILED)
            or stopped_by_budget(self._results[tid])
        ]

        out_of_time = False
        if remaining:
            logger.info("Resuming: %d tasks remaining", len(remaining))
            for task_id in remaining:
                if not self._budget.time_remaining():
                    # Left without a new result, so the run can be resumed again.
                    logger.warning(
                        "Time limit of %.0fs used up (%.0fs so far): task %s and later ones "
                        "not started. Resume with a higher limit (--time) to run them.",
                        self._budget.max_time_seconds,
                        self._budget.elapsed_seconds,
                        task_id,
                    )
                    out_of_time = True
                    break
                if task_id in state.tasks:
                    task = state.tasks[task_id]
                    # Import directly from the module to bypass the operations
                    # package __init__.py (which has fragile wildcard imports).
                    try:
                        from ..resilience import RetryTemplate

                        policy = RetryTemplate.for_task_type(task.type)
                    except Exception:
                        policy = None
                    result = await self._execute_task(
                        with_upstream_context(task, state.tasks, self._results), policy=policy
                    )
                    earlier = self._results.get(task_id)
                    if earlier is not None and stopped_by_budget(earlier):
                        # A new attempt must not replace a better answer already paid for.
                        best = max(result, earlier, key=_quality)
                        # Why the run stopped is the new attempt's; the claim check
                        # belongs to the answer it read.
                        metadata = {
                            **result.metadata,
                            "claim_check": best.metadata.get("claim_check"),
                        }
                        # Every attempt's checks count, whichever answer is kept.
                        checks = [
                            check
                            for answer in (earlier, result)
                            for check in answer.metadata.get("requirement_checks") or []
                        ]
                        if checks:
                            metadata["requirement_checks"] = checks
                        result = _dc.replace(best, metadata=metadata)
                    self._results[task_id] = result
                    # M7: build a new state instead of mutating in place
                    import dataclasses as _dc

                    state = _dc.replace(state, results={**state.results, task_id: result})

        # M7: return a new state with updated status
        import dataclasses as _dc

        # Old failed results stay in place, so the state alone can look fully run.
        final_status = ProjectStatus.TIMEOUT if out_of_time else self._determine_final_status(state)
        state = _dc.replace(state, status=final_status)
        return state

    # ------------------------------------------------------------------ #
    # Private helpers
    # ------------------------------------------------------------------ #

    def _restore_budget(self, state: ProjectState) -> None:
        """Restore persisted budget fields; reset start_time for new session."""
        if state.budget is None:
            return
        self._budget.spent_usd = state.budget.spent_usd
        self._budget.phase_spent = dict(state.budget.phase_spent)
        # Preserve original_start_time for elapsed-time calculation when resuming
        self._budget.original_start_time = state.budget.original_start_time
        # Reset start_time so the new session gets fresh wall-clock tracking
        self._budget.start_time = time.time()
        logger.info(
            "Restored budget: $%.4f already spent, $%.4f remaining",
            self._budget.spent_usd,
            self._budget.max_usd - self._budget.spent_usd,
        )
