"""
Models that think before they answer, and the room that takes.

OpenRouter counts thinking inside ``max_tokens``. A caller that asks for a 300-token
score from such a model can get an empty answer, and is still billed for it:
https://openrouter.ai/docs/guides/best-practices/reasoning-tokens

Callers keep asking for the length of the answer they want, and the time that answer
needs. The LLM client adds the room and the time. Source: ``reasoning.mandatory`` or ``reasoning.default_enabled`` in
openrouter_models.json, read 2027-01-02. A test compares the two.
"""

from __future__ import annotations

from typing import Any

from ..models import TaskType

REASONING_ROOM_TOKENS = 8192
# The time critique_cycle already gives its reasoning models.
REASONING_MIN_TIMEOUT_SECONDS = 240

THINKS_BY_DEFAULT: frozenset[str] = frozenset(
    {
        "anthropic/claude-fable-5",
        "anthropic/claude-opus-5",
        "anthropic/claude-opus-5.5",
        "anthropic/claude-opus-5.6",
        "anthropic/claude-sonnet-5",
        "anthropic/claude-sonnet-5.6",
        "deepseek/deepseek-r1-0528",
        "deepseek/deepseek-v4.1-flash-1214",
        "google/gemini-3-pro-image",
        "google/gemini-3.1-flash-image",
        "google/gemini-3.1-flash-lite",
        "google/gemini-3.1-flash-lite-image",
        "google/gemini-3.1-pro-preview",
        "google/gemini-3.5-flash",
        "google/gemini-3.5-flash-lite",
        "google/gemini-3.6-flash",
        "google/gemini-4-argon",
        "google/gemini-4-neon",
        "google/gemini-helium",
        "meta/muse-spark-1.1",
        "minimax/minimax-m2.5",
        "minimax/minimax-m2.7",
        "minimax/minimax-m4",
        "moonshotai/kimi-k2.5",
        "moonshotai/kimi-k2.6",
        "moonshotai/kimi-k2.7-code",
        "moonshotai/kimi-k3",
        "nvidia/nemotron-3-super-120b-a12b",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
        "openai/gpt-5",
        "openai/gpt-5-mini",
        "openai/gpt-5-nano",
        "openai/gpt-5.1-codex-max",
        "openai/gpt-5.4-pro",
        "openai/gpt-5.5",
        "openai/gpt-5.5-pro",
        "openai/gpt-5.6-luna",
        "openai/gpt-5.6-luna-pro",
        "openai/gpt-5.6-sol",
        "openai/gpt-5.6-sol-pro",
        "openai/gpt-5.6-terra",
        "openai/gpt-5.6-terra-pro",
        "openai/gpt-6-luna",
        "openai/gpt-6.2-sol",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.7-flash",
        "qwen/qwen3.7-max",
        "qwen/qwen3.7-plus",
        "stepfun/step-3.7-flash",
        "thinkingmachines/inkling",
        "thinkingmachines/inkling-2-small",
        "x-ai/grok-4.20-multi-agent",
        "x-ai/grok-4.3",
        "x-ai/grok-4.5",
        "z-ai/glm-4.7-flash",
        "z-ai/glm-5",
        "z-ai/glm-5.1",
        "z-ai/glm-5.2",
    }
)


# Models the catalogue does not mark, that were seen thinking all the same. MiniMax M3
# spent its whole limit on thinking in 63 of 65 scoring calls, and Claude Haiku 5.5 did in
# the one call that lists assumptions (trial builds, 2027-01-02).
SEEN_THINKING: frozenset[str] = frozenset({"anthropic/claude-haiku-5.5", "minimax/minimax-m3"})

# How hard a model should think, where its own default is a poor fit. MiniMax M4
# defaults to "max", which took a median of 38 minutes per task:
# https://artificialanalysis.ai/models/minimax-m4
REASONING_EFFORT: dict[str, str] = {"minimax/minimax-m4": "low"}

# The same, for scoring and checking claims only (TaskType.EVALUATE). At "low" Gemini Helium
# found the same planted faults as at its default, for 28% of the cost
# (scripts/compare_scorers.py, 2027-01-02). It writes code much worse at "low", so its
# other jobs keep the default.
JUDGING_EFFORT: dict[str, str] = {"google/gemini-helium": "low"}


def thinks_by_default(model_id: str) -> bool:
    """True when the model thinks before it answers unless told not to."""
    base_id = model_id.split(":", 1)[0]
    return base_id in THINKS_BY_DEFAULT or base_id in SEEN_THINKING


def with_reasoning_room(model_id: str, max_tokens: int) -> int:
    """Return the limit to send so that *max_tokens* are left for the answer."""
    if thinks_by_default(model_id):
        return max_tokens + REASONING_ROOM_TOKENS
    return max_tokens


def with_reasoning_time(model_id: str, timeout: float) -> float:
    """Return *timeout*, raised when the model needs time to think first."""
    if thinks_by_default(model_id):
        return max(timeout, REASONING_MIN_TIMEOUT_SECONDS)
    return timeout


def with_reasoning_effort(
    model_id: str, body: dict[str, Any] | None, task_type: TaskType | None = None
) -> dict[str, Any]:
    """Return the OpenRouter fields in *body*, plus the effort set for the model and job."""
    base_id = model_id.split(":", 1)[0]
    effort = REASONING_EFFORT.get(base_id)
    if task_type is TaskType.EVALUATE:
        effort = JUDGING_EFFORT.get(base_id, effort)
    if effort is None:
        return dict(body or {})
    return {"reasoning": {"effort": effort}, **(body or {})}
