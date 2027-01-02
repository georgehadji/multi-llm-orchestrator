"""
StateCoordinator — Project state lifecycle management
=======================================================
Author: Georgios-Chrysovalantis Chatzivantsidis

Handles ProjectState creation, final status determination, and summary logging.
Extracted from engine.py to dismantle the God Object.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from ..domain.task_outcome import stopped_by_budget
from ..models import ProjectState, ProjectStatus, TaskStatus

if TYPE_CHECKING:
    from ..models import Task, TaskResult, Model
    from ..budget import Budget
    from ..policy import PolicySet

logger = logging.getLogger("orchestrator.engine_core.state_coordinator")


class StateCoordinator:
    """Manages the creation and evaluation of ProjectState objects."""

    def determine_final_status(self, state: ProjectState) -> ProjectStatus:
        """Determine terminal project status based on results and budget."""
        all_tasks_executed = len(state.results) == len(state.tasks)

        # A limit only explains the outcome when it left tasks unrun. Both
        # statuses are resumable, so stamping a finished run with one makes
        # --resume find nothing to do and stamp it again.
        if not all_tasks_executed:
            if state.budget.remaining_usd <= 0:
                return ProjectStatus.BUDGET_EXHAUSTED
            if not state.budget.time_remaining():
                return ProjectStatus.TIMEOUT

        if not state.results:
            return ProjectStatus.SYSTEM_FAILURE

        # A DEGRADED task has an answer, but one below its bar: not a full success.
        all_passed = all(
            r.status in (TaskStatus.COMPLETED, TaskStatus.DEGRADED) for r in state.results.values()
        )

        none_degraded = all(r.status != TaskStatus.DEGRADED for r in state.results.values())

        degraded_heavy = any(
            r.degraded_fallback_count > r.iterations * 0.5
            for r in state.results.values()
            if r.iterations > 0
        )

        det_ok = all(r.deterministic_check_passed for r in state.results.values())

        if any(stopped_by_budget(r) for r in state.results.values()):
            return ProjectStatus.PARTIAL_SUCCESS
        if all_tasks_executed and all_passed and det_ok and none_degraded and not degraded_heavy:
            return ProjectStatus.SUCCESS
        elif all_tasks_executed and all_passed and not (det_ok and none_degraded):
            return ProjectStatus.COMPLETED_DEGRADED
        else:
            return ProjectStatus.PARTIAL_SUCCESS

    def make_state(
        self,
        project_desc: str,
        criteria: str,
        budget: Budget,
        tasks: dict[str, Task],
        results: dict[str, TaskResult],
        api_health: dict[Model, bool],
        status: ProjectStatus = ProjectStatus.PARTIAL_SUCCESS,
        execution_order: list[str] | None = None,
        policies: PolicySet | None = None,
    ) -> ProjectState:
        """Factory for ProjectState DTO."""
        return ProjectState(
            project_description=project_desc,
            success_criteria=criteria,
            budget=budget,
            tasks=tasks,
            results=dict(results),
            api_health=dict(api_health),
            status=status,
            execution_order=execution_order if execution_order is not None else list(tasks.keys()),
            policies=policies,
        )

    def log_summary(self, state: ProjectState) -> None:
        """Log a comprehensive summary of the project outcome."""
        logger.info("=" * 60)
        logger.info(f"PROJECT STATUS: {state.status.value}")
        logger.info(f"Budget: ${state.budget.spent_usd:.4f} / ${state.budget.max_usd}")
        logger.info(f"Time: {state.budget.elapsed_seconds:.1f}s / {state.budget.max_time_seconds}s")
        for tid, result in state.results.items():
            stop = result.metadata.get("stop_reason")
            logger.info(
                f"  {tid}: score={result.score:.3f} status={result.status.value} "
                f"model={result.model_used.value} iters={result.iterations} "
                f"cost=${result.cost_usd:.4f}" + (f" stop={stop}" if stop else "")
            )
        logger.info("=" * 60)
