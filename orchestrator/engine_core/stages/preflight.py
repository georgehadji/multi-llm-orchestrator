"""
PreflightStage — Final quality gate before returning result
=============================================================
"""

from __future__ import annotations

import logging
from typing import Any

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
        return {"validator": deps["validator"], "tests_first": deps.get("tests_first")}

    def __init__(self, validator: TaskValidator, tests_first: Any = None) -> None:
        self._validator = validator
        self._tests_first = tests_first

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
        if result != ctx.output and not await self._keeps_tests_passing(ctx, result):
            # The revision is written without sight of the original, so it can undo it.
            result, new_score = ctx.output, score
        if result == ctx.output:
            ctx.score = new_score if ctx.before_veto is None else min(new_score, ctx.score)
        else:
            # ValidateStage ran before this, so it has not seen the revision.
            ctx.gate_rejected = False
            ctx.output, ctx.score, ctx.critique = result, new_score, critique
            ctx = await ValidateStage().process(ctx)

        return ctx

    async def _keeps_tests_passing(self, ctx: PipelineContext, revision: str) -> bool:
        """True when *revision* passes as many of the task's tests as the current output."""
        if self._tests_first is None or ctx.test_run is None:
            return True
        tested = await self._tests_first.run_tests(
            ctx.task, ctx.test_spec, revision, ctx.model, repair=False
        )
        if tested.result.tests_passed < ctx.test_run.tests_passed:
            logger.warning("preflight revision of %s fails tests; using original", ctx.task.id)
            return False
        ctx.test_run = tested.result
        return True
