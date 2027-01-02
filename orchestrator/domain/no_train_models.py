"""
Models that can be called with a guarantee of no training on the data sent.

Source: OpenRouter's list of zero-data-retention endpoints, read 2027-01-02:
https://openrouter.ai/api/v1/endpoints/zdr
A provider that keeps nothing cannot train on it. Google's endpoints may keep
prompts that a safety filter flags, which Google does not train on:
https://openrouter.ai/docs/guides/features/zdr

Most of these models also have endpoints that do train. So the tag is true only
together with ``provider.data_collection = "deny"``, which the LLM,
image and video clients send whenever training is forbidden. If a model loses its last such endpoint, the
call fails; it is never sent to one that trains.

OpenAI's own API does not train on API data by default, so the OpenAI models hold
for direct calls too (https://openai.com/business-data/). DeepSeek's own API gives
no such promise, and is not used under a no-training policy.
"""

from __future__ import annotations

from typing import Any

NO_TRAIN_MODEL_IDS: frozenset[str] = frozenset(
    {
        "anthropic/claude-haiku-4-5",
        "anthropic/claude-haiku-4.5",
        "anthropic/claude-haiku-5.5",
        "anthropic/claude-opus-4-5",
        "anthropic/claude-opus-4-8",
        "anthropic/claude-opus-4.1",
        "anthropic/claude-opus-5",
        "anthropic/claude-opus-5.5",
        "anthropic/claude-sonnet-4-5",
        "anthropic/claude-sonnet-4.5",
        "anthropic/claude-sonnet-4.6",
        "anthropic/claude-sonnet-5",
        "anthropic/claude-sonnet-5.6",
        "deepseek/deepseek-r1-0528",
        "deepseek/deepseek-v3.2",
        "deepseek/deepseek-v4-flash",
        "deepseek/deepseek-v4-pro",
        "deepseek/deepseek-v4.1-flash-1214",
        "google/gemini-2.5-flash-image",
        "google/gemini-3-flash-preview",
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
        "google/gemma-3-27b-it",
        "google/gemma-4-31b-it",
        "krea/krea-2-large",
        "krea/krea-2-medium",
        "krea/krea-2-medium-turbo",
        "meta-llama/llama-3.3-70b-instruct",
        "meta-llama/llama-4-maverick",
        "meta-llama/llama-4-scout",
        "minimax/minimax-m2.5",
        "minimax/minimax-m2.7",
        "minimax/minimax-m3",
        "minimax/minimax-m4",
        "mistralai/mistral-large-2512",
        "moonshotai/kimi-k2.5",
        "moonshotai/kimi-k2.6",
        "moonshotai/kimi-k2.7-code",
        "moonshotai/kimi-k3",
        "nvidia/nemotron-3-super-120b-a12b",
        "nvidia/nemotron-3-ultra-550b-a55b",
        "openai/gpt-4o",
        "openai/gpt-4o-mini",
        "openai/gpt-5",
        "openai/gpt-5-mini",
        "openai/gpt-5-nano",
        "openai/gpt-5.1-codex-max",
        "openai/gpt-5.2",
        "openai/gpt-5.3-codex",
        "openai/gpt-5.4",
        "openai/gpt-5.4-mini",
        "openai/gpt-5.4-nano",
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
        "qwen/qwen3-235b-a22b-2507",
        "qwen/qwen3-coder",
        "qwen/qwen3-coder-next",
        "qwen/qwen3-next-80b-a3b-instruct",
        "qwen/qwen3.5-397b-a17b",
        "thinkingmachines/inkling",
        "thinkingmachines/inkling-2-small",
        "x-ai/grok-4.20",
        "x-ai/grok-4.20-multi-agent",
        "x-ai/grok-4.3",
        "x-ai/grok-4.5",
        "xiaomi/mimo-v2.6-flash",
        "xiaomi/mimo-v2.6-pro",
        "z-ai/glm-4.7-flash",
        "z-ai/glm-5",
        "z-ai/glm-5.2",
    }
)


def no_training_request(forbidden: bool) -> dict[str, Any]:
    """Extra OpenRouter request fields that leave out endpoints that may train on the data."""
    return {"provider": {"data_collection": "deny"}} if forbidden else {}
