"""
DecomposerService — Project decomposition with Instructor fast path + fallback.
================================================================================
Part of Application Layer. Extracted from engine.py._decompose.

Instructor (structured LLM output) is tried first; falls back to the DAG-based
Decomposer from engine_core if Instructor is unavailable or the project is too
long for its context window.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

from ..domain.billing import billed_cost
from ..domain.exceptions import OrchestratorError
from ..models import Model, estimate_cost
from .plan_check import plan_gaps, save_plan_answer
from .project_layout import LAYOUT_RULES
from .web_kinds import add_design_advice, web_kind

if TYPE_CHECKING:
    from ..models import Task

logger = logging.getLogger(__name__)

_INSTRUCTOR_MAX_CHARS = 8_000
# To charge a planning call whose bill is not known.
_USUAL_PLAN_TOKENS = 12_000


def _is_python(project_context: Any) -> bool:
    stack = getattr(project_context, "tech_stack", None)
    return isinstance(stack, list) and stack[:1] == ["python"]


async def decompose_project(
    project: str,
    criteria: str,
    model: Model,
    client: Any,
    decomposer: Any,
    api_health: dict[Any, bool],
    record_failure_fn: Callable[..., Any],
    charge_fn: Callable[..., Any],
    app_profile: Any = None,
    policy: Any = None,
    project_context: Any = None,
    allows_fn: Callable[[Model], bool] = lambda _model: True,
) -> dict[str, Task]:
    """Decompose a project description into atomic tasks.

    Tries Instructor (structured LLM output) first. Falls back to the DAG-based
    Decomposer if Instructor is unavailable, the project exceeds its context
    window, or the Instructor attempt fails.

    If ``project_context`` is provided and contains a primary language, it is
    injected into the project description so the decomposition LLM knows what
    language to target.

    Returns:
        Dict mapping ``task.id → Task``.
    """
    # ── Inject language hint from project_context into description ──────
    enhanced_project = project
    web = web_kind(project) if app_profile is None else None
    if project_context is not None and web is None:
        try:
            tech_stack = getattr(project_context, "tech_stack", None) or []
            if tech_stack:
                primary_lang = tech_stack[0] if isinstance(tech_stack, list) else str(tech_stack)
                if primary_lang and primary_lang not in ("python",):
                    enhanced_project = (
                        f"{project}\n\n"
                        f"IMPORTANT: This is a {primary_lang} project. "
                        f"All code_generation tasks MUST produce {primary_lang} code output. "
                        f"Do NOT generate Python code for this project."
                    )
                    logger.info("Injected target language into decomposition: %s", primary_lang)
        except Exception:
            pass

    request = ""
    if web is not None or (app_profile is None and _is_python(project_context)):
        rules = web.planning_rules if web is not None else LAYOUT_RULES
        enhanced_project = f"{enhanced_project}\n\n{rules}"
        request = f"{project}\n{criteria}"

    async def plan(description: str) -> dict[str, Task]:
        tasks = await _structured_plan(description, criteria, model, client, charge_fn)
        if not tasks:
            tasks = await ask_decomposer(description)
        if web is not None:
            web.place(tasks)
        return tasks

    async def ask_decomposer(description: str) -> dict[str, Task]:
        fallback_tasks: dict[str, Task] = await decomposer.decompose(
            project=description,
            criteria=criteria,
            app_profile=app_profile,
            policy=policy,
            api_health=api_health,
            record_failure_fn=record_failure_fn,
            charge_fn=charge_fn,
            project_context=project_context,
        )
        return fallback_tasks

    tasks = await plan(enhanced_project)
    gaps = plan_gaps(tasks, request, web)
    if gaps:
        logger.warning("The plan is incomplete, so it is asked for again: %s", "; ".join(gaps))
        told = "\n".join(f"- {gap}" for gap in gaps)
        tasks = await plan(
            f"{enhanced_project}\n\nAn earlier plan was refused:\n{told}\nReturn a complete plan."
        )
        gaps = plan_gaps(tasks, request, web)
    if gaps:
        raise OrchestratorError(f"The plan is incomplete, so nothing was built: {'; '.join(gaps)}")
    if web is not None:
        add_design_advice(tasks, project)
    return tasks


async def _structured_plan(
    description: str, criteria: str, model: Model, client: Any, charge_fn: Callable[..., Any]
) -> dict[str, Task]:
    """Ask for the plan as structured output. Empty when that is not possible or fails."""
    # The structured call goes to OpenRouter only.
    if len(description) > _INSTRUCTOR_MAX_CHARS or not client.has_openrouter_key:
        return {}
    try:
        from ..structured_outputs import TaskDecomposer
    except ImportError:
        logger.warning("Instructor not available, using Decomposer")
        return {}

    logger.info("Using Instructor for structured decomposition with %s", model.value)
    # This call goes past the client, so its cost is charged here. Every answer counts,
    # also one that could not be used. Instructor replaces `usage` afterwards, and the
    # amount is lost with it.
    bills: list[float | None] = []

    def note(answer: Any) -> None:
        bills.append(billed_cost(getattr(answer, "usage", None)))
        choice = (getattr(answer, "choices", None) or [None])[0]
        text = getattr(getattr(choice, "message", None), "content", "") or ""
        save_plan_answer(text, model.value, str(getattr(choice, "finish_reason", "")))

    try:
        try:
            result = await TaskDecomposer(api_client=client).decompose(  # type: ignore[no-untyped-call]
                project_description=description,
                success_criteria=criteria,
                model=model.value,
                max_retries=1,
                extra_body=client.openrouter_body(),
                on_response=note,
            )
        finally:
            estimate = estimate_cost(
                model, (len(description) + len(criteria)) // 4, _USUAL_PLAN_TOKENS
            )
            # A call that gave no answer may have been billed too.
            cost = sum(estimate if b is None else b for b in bills or [None])
            try:
                await charge_fn(cost)
            except Exception:
                logger.warning("The planning call was not charged", exc_info=True)
        tasks = {task.id: task for task in result.to_tasks()}
    except Exception as e:
        logger.warning(
            "Instructor decomposition failed (%s: %s), using Decomposer",
            type(e).__name__,
            str(e)[:200],
        )
        return {}
    logger.info("Instructor decomposition succeeded: %d tasks", len(tasks))
    return tasks
