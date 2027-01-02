"""
RunContext — Per-run mutable state for the Orchestrator
========================================================
Author: Georgios-Chrysovalantis Chatzivantsidis

Encapsulates all mutable per-run state that was previously stored as
instance attributes on ``Orchestrator`` (engine.py).  Each top-level
entry point (``run_project``, ``run_job``, ``run_project_streaming``)
creates a fresh ``RunContext`` so concurrent calls do not share mutable
state.

Usage:
    ctx = RunContext(project_id="abc", budget=Budget())
    engine._run_ctx = ctx
    # All downstream code reads ctx.results, ctx.budget, etc.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Iterator

from ..models import TaskResult


@dataclass
class RunContext:
    """Per-run mutable state for the Orchestrator.

    One instance is created per ``run_project()`` / ``run_job()`` /
    ``run_project_streaming()`` call.  Fields are plain attributes
    (not properties) so existing code that reads ``self.ctx.attr``
    works without indirection.

    Note:
        This is distinct from ``unattended_guard.RunContext``, which
        holds pre-flight check metadata (daily cap, max-retries, etc.)
        and is used by ``UnattendedGuard.validate()``.  The two serve
        different phases of the execution lifecycle and are intentionally
        separate.
    """

    # ── Project identity ──────────────────────────────────────────────
    project_id: str = ""
    """Unique identifier for the current project run."""

    # ── Results and task state ─────────────────────────────────────────
    results: dict[str, TaskResult] = field(default_factory=dict)
    """Per-task results accumulated during this run."""

    channels: dict[str, Any] = field(default_factory=dict)
    """Task communication channels for this run."""

    # ── Budget & policies (set by run_job) ─────────────────────────────
    budget: Any = None
    """Per-run Budget instance.  Set by ``run_job()`` before delegation."""

    active_policies: Any = None
    """PolicySet active for this run.  Set by ``run_job()``."""

    quality_targets: dict[Any, float] = field(default_factory=dict)
    """Score each TaskType must reach in this run, from the project file or JobSpec."""

    max_parallel_tasks: int = 3
    """Max parallel tasks for this run.  May be overridden by JobSpec."""

    quality_mode: str = "standard"
    """Quality mode for this run.  Set by ``run_job()``."""

    # ── Per-run flags ──────────────────────────────────────────────────
    analyze_on_complete: bool = False
    """Whether to run post-project analysis on completion."""

    # ── Streaming ──────────────────────────────────────────────────────
    event_bus: Any = None
    """Per-streaming-run event bus.  Set by ``run_project_streaming()``."""

    # ── Convenience accessors ──────────────────────────────────────────

    @property
    def task_count(self) -> int:
        """Number of tasks that have results."""
        return len(self.results)

    @property
    def completed_count(self) -> int:
        """Number of COMPLETED tasks."""
        from ..models import TaskStatus

        return sum(
            1 for r in self.results.values() if getattr(r, "status", None) == TaskStatus.COMPLETED
        )

    @property
    def failed_count(self) -> int:
        """Number of FAILED tasks."""
        from ..models import TaskStatus

        return sum(
            1 for r in self.results.values() if getattr(r, "status", None) == TaskStatus.FAILED
        )

    def apply_budget(self, budget: Any) -> None:
        """Apply a per-run budget to the shared Budget object, in place.

        Stages keep the Budget the container gave them, so rebinding
        ``self.budget`` would leave them charging the old one.
        """
        if budget is None:
            return
        if self.budget is None:
            self.budget = budget
        elif budget is not self.budget:
            self.budget.reset_limits(budget)

    @contextlib.contextmanager
    def job_scope(self, spec: Any) -> Iterator[None]:
        """Apply a JobSpec's settings, and drop its rules and limits when the job ends."""
        parallelism = self.max_parallel_tasks
        self.apply_budget(spec.budget)
        if self.budget is not None:
            self.budget.restart_clock()  # the spec may hold this very budget
        self.active_policies = spec.policy_set
        self.quality_targets = dict(getattr(spec, "quality_targets", None) or {})
        self.quality_mode = getattr(spec, "quality_mode", "standard")
        if spec.max_parallel_tasks:
            self.max_parallel_tasks = spec.max_parallel_tasks
        try:
            yield
        finally:
            self.active_policies = None
            self.quality_targets = {}
            self.max_parallel_tasks = parallelism

    def reset(
        self,
        *,
        project_id: str = "",
        budget: Any = None,
        analyze_on_complete: bool = False,
        policies: Any = None,
        quality_targets: dict[Any, float] | None = None,
    ) -> None:
        """Reset all mutable state for a new run.

        This is the lightweight path used by ``run_project()``.
        ``run_job()`` additionally sets ``active_policies``,
        ``max_parallel_tasks``, and ``quality_mode`` after calling this.
        """
        self.project_id = project_id
        self.results.clear()
        self.channels.clear()
        self.analyze_on_complete = analyze_on_complete
        # Policies belong to one run: a job's rules must not follow a later run.
        self.active_policies = policies
        self.quality_targets = dict(quality_targets or {})

        self.apply_budget(budget)
        if self.budget is not None:
            # The limit is for one run; an engine may have been idle since the last.
            self.budget.restart_clock()

        # Reset streaming-scoped fields
        self.event_bus = None
