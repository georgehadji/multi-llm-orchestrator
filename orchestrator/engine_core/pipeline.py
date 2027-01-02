"""
TaskPipeline — Composable task execution pipeline
===================================================
Author: Georgios-Chrysovalantis Chatzivantsidis

Core abstractions for the Strangler Fig extraction of engine.py _execute_task.

Orchestrator._execute_task() delegates to TaskPipeline which runs
pluggable PipelineStage instances in order.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Protocol

from ..models import Model, Task, TaskResult, TaskStatus

logger = logging.getLogger("orchestrator.engine_core.pipeline")

# abort_reason values that mean "run the pipeline again", not "stop the task".
# Any other non-empty reason stops the task and is kept on the TaskResult as
# metadata["stop_reason"].
RETRY_REASONS: frozenset[str] = frozenset({"retry_for_quality", "ara_retry", "vs_retry_escape"})

# What belongs to one attempt. The executor keeps these for the best attempt.
_ATTEMPT_FIELDS = (
    "output",
    "score",
    "critique",
    "model",
    "reviewer_model",
    "deterministic_check_passed",
    "preflight_result",
    "claim_check",
    "test_run",
    "evaluation_failed",
    "evaluation_error",
)


@dataclass
class PipelineContext:
    """Mutable state carried through pipeline stages.

    Each stage reads from and writes to this context. The pipeline
    orchestrator loops until ctx.should_abort is set or all stages
    have been visited.

    Attributes:
        task: The task being executed.
        attempt: Current self-consistency attempt (0-based).
        output: Latest generated output text.
        revised_output: Output from the revision stage.
        score: Latest evaluation score (0.0-1.0).
        critique: Latest critique text.
        model: The model used for generation.
        reviewer_model: The model used for critique/review.
        tokens_used: Cumulative token counts per attempt.
        cost_usd: Cumulative cost.
        should_abort: If True, stop pipeline after this stage.
        abort_reason: Reason for abort (e.g. "retry_for_quality").
        attempt_history: Records of each attempt for diagnostics.
        preflight_result: Result from preflight check stage.
        evaluation_failed: If True, no model scored this output; ``score`` is a placeholder.
        evaluation_error: Error message when evaluation_failed is True.
        deterministic_check_passed: False when a hard validator rejected the output.
        claim_check: What the claim check found in the output, or None.
        requirement_checks: What the requirement check said about each attempt, in order.
        before_veto: Score and critique from before that rejection, or None.
    """

    task: Task
    attempt: int = 0
    output: str = ""
    revised_output: str = ""
    score: float = 0.0
    critique: str = ""
    model: Model | None = None
    reviewer_model: Model | None = None
    tokens_used: dict[str, int] = field(default_factory=lambda: {"input": 0, "output": 0})
    cost_usd: float = 0.0
    should_abort: bool = False
    abort_reason: str = ""
    attempt_history: Any = field(default_factory=list)
    preflight_result: Any = None
    # SkillOpt: injected skill document prepended to the system prompt by GenerateStage.
    # Set to "" (default) when skill_optimization is disabled or no skill exists yet.
    skill_prefix: str = ""
    # Design-critique results (defaults when the design-critique stage is
    # skipped, e.g. for non-frontend tasks or empty output).
    design_score: float = 0.0
    design_critique: str = ""
    # Whether evaluation stage failed (exception) — downstream stages should
    # treat score=0.0 from a failed evaluator differently than score=0.0 from
    # a pass that genuinely scored zero.
    evaluation_failed: bool = False
    # Error message if evaluation failed.
    evaluation_error: str = ""
    deterministic_check_passed: bool = True
    # The evaluator's own checks (syntax) rejected this output.
    gate_rejected: bool = False
    before_veto: tuple[float, str] | None = None
    claim_check: dict[str, Any] | None = None
    requirement_checks: list[dict[str, Any]] = field(default_factory=list)
    # Tests-first: the suite written for the task, kept across its attempts, and
    # how this attempt's output did against it (a TestExecutionResult), or None.
    test_spec: Any = None
    test_run: Any = None

    def reset_for_retry(self) -> None:
        """Reset mutable state for a retry attempt while preserving task context."""
        self.should_abort = False
        self.abort_reason = ""

    def set_new_output(self, text: str) -> None:
        """Store newly generated text and drop what was said about the old one."""
        self.output = text
        self.score = 0.0
        self.critique = ""
        self.reviewer_model = None
        self.before_veto = None
        self.deterministic_check_passed = True
        self.preflight_result = None
        self.claim_check = None
        self.test_run = None
        self.evaluation_failed = False
        self.evaluation_error = ""
        self.gate_rejected = False

    @property
    def rank(self) -> tuple[bool, bool, float]:
        """Order of attempts: any output beats none, valid beats rejected, then score."""
        has_output = bool(self.output and self.output.strip())
        return has_output, self.deterministic_check_passed, self.score

    def snapshot(self) -> dict[str, Any]:
        """Return the current attempt's result, for ``restore``."""
        return {name: getattr(self, name) for name in _ATTEMPT_FIELDS}

    def restore(self, attempt: dict[str, Any]) -> None:
        """Put back an earlier attempt's result."""
        for name, value in attempt.items():
            setattr(self, name, value)

    def to_task_result(self, status: TaskStatus = TaskStatus.COMPLETED) -> TaskResult:
        """Convert accumulated pipeline state into a TaskResult.

        Args:
            status: Final task status (COMPLETED, FAILED, DEGRADED).

        Returns:
            TaskResult populated from pipeline context.
        """
        return TaskResult(
            task_id=self.task.id,
            output=self.output,
            score=self.score,
            model_used=self.model or Model.GPT_4O_MINI,
            reviewer_model=self.reviewer_model,
            tokens_used=dict(self.tokens_used),
            iterations=self.attempt + 1,
            cost_usd=self.cost_usd,
            status=status,
            critique=self.critique,
            deterministic_check_passed=self.deterministic_check_passed,
            attempt_history=list(self.attempt_history),
            preflight_result=self.preflight_result,
            preflight_passed=(
                self.preflight_result is None or getattr(self.preflight_result, "passed", True)
            ),
            task_type=self.task.type.value,
            test_files=(
                {self.test_spec.test_file_name: self.test_spec.test_code} if self.test_spec else {}
            ),
            tests_passed=self.test_run.tests_passed if self.test_run else 0,
            tests_total=self.test_run.tests_run if self.test_run else 0,
            metadata={
                name: value
                for name in ("claim_check", "requirement_checks")
                if (value := getattr(self, name))
            },
        )


class PipelineStage(Protocol):
    """A single stage in the task execution pipeline.

    Implementations receive a PipelineContext and return it (possibly
    with modifications). Set ctx.should_abort to True to stop the
    pipeline after this stage completes.
    """

    async def process(self, ctx: PipelineContext) -> PipelineContext:
        """Transform the PipelineContext.

        Args:
            ctx: Current pipeline state.

        Returns:
            Updated pipeline context.
        """
        ...


class TaskPipeline:
    """Composable task execution pipeline.

    Runs a sequence of PipelineStage instances in order. After each
    stage, checks ctx.should_abort. If set, stops early.

    Args:
        stages: Ordered list of pipeline stages.
    """

    def __init__(self, stages: list[PipelineStage]) -> None:
        self._stages = list(stages)

    async def run(self, ctx: PipelineContext) -> PipelineContext:
        """Execute all stages in order.

        Args:
            ctx: Initial pipeline context.

        Returns:
            PipelineContext after all (non-aborted) stages have run.
        """
        for stage in self._stages:
            if ctx.should_abort:
                break
            name = type(stage).__name__
            logger.debug("pipeline stage: %s (task=%s)", name, ctx.task.id)
            try:
                ctx = await self._run_stage(stage, ctx)
            except Exception as exc:
                logger.error(
                    "pipeline stage %s failed for task %s: %s",
                    name,
                    ctx.task.id,
                    exc,
                )
                ctx.should_abort = True
                ctx.abort_reason = f"stage_error:{name}:{exc}"
                break
        return ctx

    async def _run_stage(self, stage: PipelineStage, ctx: PipelineContext) -> PipelineContext:
        """Run one stage. The profiling pipeline overrides this."""
        return await stage.process(ctx)
