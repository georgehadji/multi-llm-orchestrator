"""
PreflightStage — Final quality gate before returning result
=============================================================
"""

from __future__ import annotations

import logging
from ..pipeline import PipelineContext
from ...engine_core.validator import TaskValidator
from .validate import ValidateStage

logger = logging.getLogger("orchestrator.engine_core.stages.preflight")


class PreflightStage:
    """Run preflight quality check on the final output.

    Delegates to TaskValidator.run_preflight_check() for the
    PASS/WARN/ENRICH/BLOCK gate logic.
    """

    # Pipeline stage ordering — lower values run first
    priority: int = 600

    @classmethod
    def build_kwargs(cls, **deps):
        return {"validator": deps["validator"]}

    def __init__(self, validator: TaskValidator) -> None:
        self._validator = validator

    async def process(self, ctx: PipelineContext) -> PipelineContext:
        """Run preflight check on the best output."""
        if ctx.model is None or not ctx.output:
            return ctx

        # A veto belongs to the original. Judge a revision from the score before it.
        score, critique = ctx.before_veto or (ctx.score, ctx.critique)
        result, new_score, pf_result = await self._validator.run_preflight_check(
            task=ctx.task,
            output=ctx.output,
            score=score,
            primary=ctx.model,
        )
        ctx.preflight_result = pf_result
        if result == ctx.output:
            ctx.score = new_score if ctx.before_veto is None else min(new_score, ctx.score)
        else:
            # ValidateStage ran before this, so it has not seen the revision.
            ctx.output, ctx.score, ctx.critique = result, new_score, critique
            ctx = await ValidateStage().process(ctx)

        return ctx
