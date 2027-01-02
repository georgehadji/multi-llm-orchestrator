"""
GenerateStage — LLM code/text generation
==========================================
"""

from __future__ import annotations

import logging
from typing import Any

from ..pipeline import PipelineContext
from ...domain.ports import LLMClient
from ...budget import Budget
from ...constants import DEFAULT_MAX_TOKENS
from ...crosscutting.config import flags
from ...model_selector import ModelSelector
from ...domain.reasoning_room import with_reasoning_room
from ...models import FALLBACK_CHAIN, Model, TaskType, estimate_cost
from ...prompt_builder import SystemPrompt

from ...domain.ports import VSSamplerPort
from ...operations.resilience import STAGE_RETRY_GENERATE

logger = logging.getLogger("orchestrator.engine_core.stages.generate")


class GenerateStage:
    """Generate output for a task using the primary model.

    Handles model selection (respecting preferred_model override),
    prompt construction, and API call with timeout.
    """

    # Pipeline stage ordering — lower values run first
    priority: int = 100

    @classmethod
    def build_kwargs(cls, **deps):
        return {
            "client": deps["client"],
            "budget": deps["budget"],
            "selector": deps["selector"],
            "vs_sampler": deps.get("vs_sampler"),
            "record_failure_fn": deps.get("record_failure_fn"),
            "record_success_fn": deps.get("record_success_fn"),
            "tests_first": deps.get("tests_first"),
            "write_reserve": deps.get("write_reserve"),
        }

    def __init__(
        self,
        client: LLMClient,
        budget: Budget,
        selector: ModelSelector,
        event_bus: object = None,
        hook_registry: object = None,
        vs_sampler: VSSamplerPort | None = None,
        vs_selector: Any | None = None,
        record_failure_fn: Any | None = None,
        record_success_fn: Any | None = None,
        tests_first: Any | None = None,
        write_reserve: Any | None = None,
    ) -> None:
        self._client = client
        self._tests_first = tests_first
        self._write_reserve = write_reserve
        # async (model, error) -> None; the engine late-binds its health tracker.
        self._record_failure_fn = record_failure_fn
        # async (model, response) -> None; resets the failure count. Without it
        # "consecutive failures" never resets and the breaker latches open.
        self._record_success_fn = record_success_fn
        self._vs_sampler = vs_sampler
        self._vs_selector = vs_selector
        self._budget = budget
        self._selector = selector
        self._event_bus = event_bus
        self._hook_registry = hook_registry

    async def process(self, ctx: PipelineContext) -> PipelineContext:
        """Run generation for the current task.

        Selects model, builds prompt, calls LLM, stores output.
        """
        task = ctx.task
        # Cheap early exit; the standard path below also reserves per call.
        # What other calls hold does not count: most of it comes back.
        if self._budget.remaining_usd <= 0 and self._budget.spent_usd >= self._budget.max_usd:
            ctx.should_abort = True
            ctx.abort_reason = "budget_exhausted"
            return ctx
        model = task.preferred_model
        if model is None or not self._selector.allows(model):
            model = self._selector.select(task.type)
        if model is None:
            ctx.should_abort = True
            ctx.abort_reason = "no_permitted_model"
            return ctx
        ctx.model = model

        target_lang = getattr(task, "target_language", "") or ""
        system_prompt = SystemPrompt.build(
            task_type=task.type.value,
            mode=task.mode or "production",
            target_language=target_lang,
        )
        # SkillOpt: prepend the injected skill document when available
        if ctx.skill_prefix:
            system_prompt = f"<skill>\n{ctx.skill_prefix}\n</skill>\n\n{system_prompt}"

        prompt_text = task.prompt
        if task.context:
            prompt_text = f"{task.context}\n\n{prompt_text}"
        if task.revision_context:
            prompt_text = f"{task.revision_context}\n\n{prompt_text}"

        if self._tests_first is not None:
            if ctx.attempt == 0:
                ctx.test_spec = await self._tests_first.write_tests(task, task.context, model)
            if ctx.test_spec is not None:
                prompt_text += (
                    "\n\nYour code is saved as main.py and must pass these tests. Do not "
                    f"include the tests in your answer.\n```python\n{ctx.test_spec.test_code}\n```"
                )

        # ── CodeWhale Phase 6: VS-first generation ──────────────────────────
        # When vs_generate flag is on, model tier allows it, and we're not
        # already in a retry, use VerbalizedSampler to generate k diverse
        # candidates, then pick the highest-probability one.
        if (
            flags.vs_generate
            and task.type == TaskType.CODE_GEN
            and not ctx.should_abort
            and "[VS_RETRY_ESCAPE]" not in prompt_text
        ):
            try:
                from ...models import vs_variant_for

                cfg = vs_variant_for(model, default_k=flags.vs_k)
                if cfg is not None:
                    if self._vs_sampler is not None:
                        candidates = await self._vs_sampler.sample(
                            prompt=prompt_text,
                            model=model,
                            cfg=cfg,
                            system_extra=system_prompt,
                            max_tokens=task.max_output_tokens,
                            timeout=160,
                        )
                    else:
                        candidates = []
                    if candidates:
                        # Use CandidateSelector if reranking is enabled
                        if self._vs_selector is not None and flags.vs_reranking_enabled:
                            best = await self._vs_selector.select(task, candidates)
                            if best is not None:
                                best_text = best.text
                            else:
                                best_text = candidates[0].text
                        else:
                            # Default: highest-probability candidate
                            best_text = candidates[0].text
                        ctx.set_new_output(best_text)
                        # Cost is tracked inside VerbalizedSampler.sample() via budget.charge;
                        # VSCandidate has no cost_usd so we do not double-count here.
                        # Use existing token tracking fallback for VS calls
                        ctx.tokens_used["output"] += len(best_text.split())
                        logger.info(
                            "VS-first: task %s, %d candidates, " "top prob=%.3f, output_len=%d",
                            task.id,
                            len(candidates),
                            candidates[0].probability,
                            len(best_text),
                        )
                        return ctx
                    logger.info(
                        "VS-first returned no candidates for %s — "
                        "falling back to standard generation",
                        task.id,
                    )
            except Exception as exc:
                logger.warning("VS-first generation failed for %s: %s", task.id, exc)

        # Standard generation path (flag off, budget model, or VS failed).
        # Reserve the estimate first so tasks running in parallel cannot all
        # pass the cap check and then overspend together; commit the actual
        # cost after the call, or release the hold if every attempt fails.
        # A provider error gets exactly one hop down FALLBACK_CHAIN; a second
        # failure is a named abort, never an unbounded walk.
        # When the budget cannot pay for a full-length answer, ask for a shorter one.
        max_tokens = task.max_output_tokens
        while True:
            reserved = self._estimate_call_cost(model, max_tokens, prompt_text, system_prompt)
            if await self._budget.reserve(reserved, wait=True):
                break
            if max_tokens <= DEFAULT_MAX_TOKENS:
                ctx.should_abort = True
                ctx.abort_reason = "budget_exhausted"
                return ctx
            max_tokens = max(DEFAULT_MAX_TOKENS, max_tokens // 2)
        if max_tokens < task.max_output_tokens:
            logger.warning(
                "Little budget left: task %s may use %d output tokens, not %d",
                task.id,
                max_tokens,
                task.max_output_tokens,
            )
        committed = False
        try:
            try:
                response = await self._call(model, prompt_text, system_prompt, max_tokens)
            except Exception as exc:
                await self._record_failure(model, exc)
                fallback = FALLBACK_CHAIN.get(model)
                if fallback is not None and not (
                    self._selector.allows(fallback) and self._selector.is_healthy(fallback)
                ):
                    # With no healthy alternative, a tripped fallback is still worth trying.
                    last = fallback if self._selector.allows(fallback) else None
                    fallback = next(
                        (m for m in self._selector.available_models(task.type) if m != model), last
                    )
                if fallback is None or fallback == model:
                    return self._abort_provider_error(ctx, model, exc)
                logger.warning(
                    "Generation on %s failed for task %s (%s); retrying once on %s",
                    getattr(model, "value", model),
                    task.id,
                    exc,
                    fallback.value,
                )
                try:
                    response = await self._call(fallback, prompt_text, system_prompt, max_tokens)
                except Exception as exc2:
                    await self._record_failure(fallback, exc2)
                    return self._abort_provider_error(ctx, fallback, exc2)
                ctx.model = fallback
            # Charge at the call site, the way the VS path, the evaluator and
            # the validator's revision call all do. ctx.cost_usd is only a
            # per-task tally; without this the run's dominant spend never
            # reaches Budget and max_usd caps nothing.
            await self._budget.commit_reservation(reserved, response.cost_usd, "generation")
            committed = True
            if self._write_reserve is not None:
                self._write_reserve.wrote(task.id, response.cost_usd, reserved)
        finally:
            if not committed:
                await self._budget.release_reservation(reserved)

        await self._record_success(ctx.model, response)
        if isinstance(response.model, Model):
            # A retired model is answered by its replacement: name the one that wrote this.
            ctx.model = response.model
        ctx.set_new_output(response.text)
        ctx.cost_usd += response.cost_usd
        # APIResponse carries the counts itself; it has no `.usage`.
        ctx.tokens_used["input"] += getattr(response, "input_tokens", 0) or 0
        ctx.tokens_used["output"] += getattr(response, "output_tokens", 0) or 0

        if ctx.test_spec is not None:
            await self._run_tests(ctx)
        return ctx

    async def _run_tests(self, ctx: PipelineContext) -> None:
        """Run the task's tests on the new output, repairing it on the first attempt."""
        try:
            tested = await self._tests_first.run_tests(
                ctx.task, ctx.test_spec, ctx.output, ctx.model, repair=ctx.attempt == 0
            )
        except Exception as exc:
            # The code is there and paid for; review and evaluation still judge it.
            logger.warning("Running the tests for task %s failed: %s", ctx.task.id, exc)
            return
        if tested.code is not None:
            ctx.set_new_output(f"```python\n{tested.code}\n```")
        ctx.test_run = tested.result

    async def _call(self, model: Any, prompt_text: str, system_prompt: str, max_tokens: int) -> Any:
        return await self._client.call(
            model=model,
            prompt=prompt_text,
            system=system_prompt,
            max_tokens=max_tokens,
            temperature=0.3,
            timeout=160,
            retries=STAGE_RETRY_GENERATE,
        )

    async def _record_failure(self, model: Any, error: Exception) -> None:
        if self._record_failure_fn is None:
            return
        try:
            await self._record_failure_fn(model, error)
        except Exception as exc:
            logger.debug("Health tracker record_failure failed: %s", exc)

    async def _record_success(self, model: Any, response: Any) -> None:
        if self._record_success_fn is None:
            return
        try:
            await self._record_success_fn(model, response)
        except Exception as exc:
            logger.debug("Health tracker record_success failed: %s", exc)

    @staticmethod
    def _abort_provider_error(
        ctx: PipelineContext, model: Any, error: Exception
    ) -> PipelineContext:
        logger.error(
            "Generation failed for task %s on %s: %s",
            ctx.task.id,
            getattr(model, "value", model),
            error,
        )
        ctx.should_abort = True
        ctx.abort_reason = "provider_error"
        return ctx

    @staticmethod
    def _estimate_call_cost(
        model: Any, max_tokens: int, prompt_text: str, system_prompt: str
    ) -> float:
        """Worst-case cost of one call: prompt at ~4 chars/token, full output and thinking."""
        input_tokens = (len(prompt_text) + len(system_prompt)) // 4
        return estimate_cost(
            model, input_tokens, with_reasoning_room(getattr(model, "value", ""), max_tokens)
        )
