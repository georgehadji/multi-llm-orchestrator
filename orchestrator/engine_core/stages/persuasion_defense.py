"""
PersuasionDefenseStage — Post-generation hallucination verification
=====================================================================
Author: Georgios-Chrysovalantis Chatzivantsidis

ARA Phase 3: Runs PersuasionDefense on CODE_GEN outputs to catch
unsupported claims. Wraps the PersuasionDefensePipeline
from ara_pipelines.py into a pipeline stage.

Extract claims -> NLI verify -> conflict surface -> record the verdict.

The verdict does not block delivery yet. Until DA-46 was fixed the check could not
read the answers it asks for, so how often it rejects good code is unknown.
``claim_check.would_block`` in the task result says what blocking would have done;
decide with real runs.
"""

from __future__ import annotations

import logging

from ...ara_pipelines import ReasoningMethod

logger = logging.getLogger("orchestrator.engine_core.stages.persuasion_defense")

from ..pipeline import PipelineContext
from ...crosscutting.config import flags


class PersuasionDefenseStage:
    """Post-generation hallucination verification for code tasks.

    Runs PersuasionDefense on CODE_GEN task outputs to verify
    factual claims against the output and the request. Records the
    result on the task; never stops it.
    """

    # Pipeline stage ordering — lower values run first
    priority: int = 500

    @classmethod
    def build_kwargs(cls, **deps: object) -> dict[str, object]:
        # Its verdict is recorded and nothing acts on it, while it costs up to three calls
        # per attempt: 42% of a trial build. So it runs only when asked for.
        return {"ara_integration": deps.get("ara") if flags.claim_check_enabled else None}

    def __init__(self, ara_integration: object = None) -> None:
        self._ara = ara_integration

    async def process(self, ctx: PipelineContext) -> PipelineContext:
        """Run PersuasionDefense verification on task output."""
        from ...models import TaskType

        if ctx.task.type != TaskType.CODE_GEN:
            return ctx
        if not ctx.output:
            return ctx
        if self._ara is None:
            return ctx

        try:
            # Create a verification sub-task
            from ...models import Task, TaskStatus

            verify_task = Task(
                id=f"{ctx.task.id}_verify",
                type=TaskType.EVALUATE,
                prompt=ctx.output[:4000],
                max_output_tokens=1000,
            )

            result = await self._ara.execute_task_with_pipeline(
                task=verify_task,
                context=ctx.task.prompt[:4000],
                method=ReasoningMethod.PERSUASION_DEFENSE,
            )

            # A run that could not verify returns 0.0 for "not evaluated". That
            # says nothing about the output, so there is no verdict to record.
            if (
                result.metadata.get("execution_mode") == "fallback_standard"
                or result.status == TaskStatus.FAILED
            ):
                logger.warning("PersuasionDefense could not verify task %s", ctx.task.id)
                return ctx

            checked = result.metadata.get("checked", 0)
            ctx.claim_check = {
                "score": result.score,
                "claims": result.metadata.get("claims", 0),
                "checked": checked,
                "verified": result.metadata.get("verified", 0),
                "conflicts": result.metadata.get("conflicts", 0),
                "unsupported": result.metadata.get("unsupported", []),
                "would_block": checked > 0 and result.score < 0.5,
            }
            if ctx.claim_check["would_block"]:
                logger.warning(
                    "PersuasionDefense would block task %s (recorded only): %s",
                    ctx.task.id,
                    ctx.claim_check,
                )

        except Exception as exc:
            logger.warning("PersuasionDefense failed for task %s: %s", ctx.task.id, exc)
            # Fail-open: don't block delivery on verification error

        return ctx
