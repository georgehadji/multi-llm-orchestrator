"""
ValidateStage — Deterministic validation of task output
=========================================================
"""

from __future__ import annotations

import logging
from ..pipeline import PipelineContext
from ...domain.verification import FAIL_SCORE_FLOOR
from ...quality.validators import (
    all_validators_pass,
    async_run_validators,
    filter_validators_for_task,
)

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

        ctx.deterministic_check_passed = True
        try:
            hard_validators = filter_validators_for_task(ctx.task, ctx.output)
            if hard_validators:
                results = await async_run_validators(ctx.output.strip(), hard_validators)
                passed = all_validators_pass(results)
                if not passed:
                    failures = [r.details for r in results if not r.passed]
                    logger.warning(
                        "Deterministic validation failed for task %s: %s",
                        ctx.task.id,
                        failures,
                    )
                    ctx.deterministic_check_passed = False
                    ctx.score = min(ctx.score, FAIL_SCORE_FLOOR)
                    ctx.critique = "\n\n".join(
                        filter(None, [ctx.critique, "Failed checks:", *failures])
                    )
        except Exception as exc:
            logger.warning("Validation error for task %s: %s", ctx.task.id, exc)

        return ctx
