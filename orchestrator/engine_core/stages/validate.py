"""
ValidateStage — Deterministic validation of task output
=========================================================
"""

from __future__ import annotations

import logging
from ..pipeline import PipelineContext
from ...domain.verification import FAIL_SCORE_FLOOR
from ...quality.validators import hard_validator_failures

logger = logging.getLogger("orchestrator.engine_core.stages.validate")


class ValidateStage:
    """Run deterministic validators on generated output.

    Checks syntax, tests, and other hard validators configured
    on the task. "Hard" means they veto: a failure caps the score, so the
    task is retried, and the retry is told what failed.
    """

    # Pipeline stage ordering — lower values run first
    priority: int = 400

    @classmethod
    def build_kwargs(cls, **deps):
        return {}

    def __init__(self) -> None:
        pass

    async def process(self, ctx: PipelineContext) -> PipelineContext:
        """Run deterministic validators."""
        if not ctx.output:
            return ctx

        ctx.deterministic_check_passed = not ctx.gate_rejected
        ctx.before_veto = None
        try:
            failures = await hard_validator_failures(ctx.task, ctx.output)
            if failures:
                logger.warning(
                    "Deterministic validation failed for task %s: %s", ctx.task.id, failures
                )
                ctx.deterministic_check_passed = False
                ctx.before_veto = (ctx.score, ctx.critique)
                ctx.score = min(ctx.score, FAIL_SCORE_FLOOR)
                ctx.critique = "\n\n".join(
                    filter(None, [ctx.critique, "Failed checks:", *failures])
                )
        except Exception as exc:
            logger.warning("Validation error for task %s: %s", ctx.task.id, exc)

        return ctx
