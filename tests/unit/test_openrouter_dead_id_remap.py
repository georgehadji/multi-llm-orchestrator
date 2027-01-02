"""Pins the 2026-10-31 remap of OpenRouter ids that left the live catalogue.

Offline counterpart of ``test_openrouter_model_audit.py``: no network. Each dead
id must redirect to its approved replacement in a single hop, and no
``UNAVAILABLE_MODELS`` value may itself be a key (a chain would resolve to a
dead id after one hop).
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from orchestrator.domain.model_registry import ModelRegistry
from orchestrator.domain.services.config_services import CostService
from orchestrator.infrastructure.llm_client import UnifiedClient
from orchestrator.model_selector import ModelSelector
from orchestrator.models import COST_TABLE, FALLBACK_CHAIN, ROUTING_TABLE, Model, TaskType

pytestmark = pytest.mark.unit

APPROVED_REMAP = {
    "moonshotai/kimi-k2.5": "moonshotai/kimi-k2.6",
    "google/gemini-3.6-flash": "google/gemini-helium",
    "anthropic/claude-opus-4": "anthropic/claude-opus-5",
    "anthropic/claude-opus-4.1": "anthropic/claude-opus-5",
    "microsoft/phi-4": "google/gemma-3-27b-it",
    "mistralai/codestral-2508": "mistralai/mistral-large-2512",
    "mistralai/devstral-2512": "mistralai/mistral-large-2512",
    "anthropic/claude-sonnet-4": "anthropic/claude-sonnet-4.5",
    "openai/o1": "openai/gpt-5.2",
    "openai/o1-pro": "openai/gpt-5.6-sol-pro",
    "openai/o3-mini": "openai/gpt-5-mini",
    "openai/o4-mini": "openai/gpt-5-mini",
    "openai/o4": "openai/gpt-5-mini",
    "qwen/qwen3-max": "qwen/qwen3.7-max",
    "qwen/qwen3-max-thinking": "qwen/qwen3.7-max",
    "qwen/qwen-3-max-thinking": "qwen/qwen3.7-max",
    "qwen/qwen3-235b-a22b": "qwen/qwen3-235b-a22b-2507",
    "qwen/qwen3-coder-plus": "qwen/qwen3-coder",
    "qwen/qwen3-next-80b-a3b-thinking": "qwen/qwen3-next-80b-a3b-instruct",
    "poolside/laguna-s-2.1": "qwen/qwen3-coder-next",
    "google/gemini-2.5-pro": "google/gemini-3.1-pro-preview",
    "google/gemini-3-pro-image-preview": "google/gemini-3-pro-image",
    "google/gemini-3.1-flash-image-preview": "google/gemini-3.1-flash-image",
    "meituan/longcat-2.0": "deepseek/deepseek-v4-flash",
    "moonshotai/kimi-k2": "moonshotai/kimi-k2.6",
    "moonshotai/kimi-k2-0905": "moonshotai/kimi-k2.6",
    "moonshotai/kimi-k2-thinking": "moonshotai/kimi-k2.6",
    "nousresearch/hermes-3-llama-3.1-70b": "meta-llama/llama-3.3-70b-instruct",
    "openai/gpt-5-image": "openai/gpt-5.4-image-2",
    "openai/gpt-5-image-mini": "google/gemini-3.1-flash-image",
    "openai/o3": "openai/gpt-5.2",
    "openai/o3-pro": "openai/gpt-5.6-sol-pro",
    "qwen/qwen3-235b-a22b-thinking-2507": "qwen/qwen3.7-plus",
    "stepfun/step-3.5-flash": "stepfun/step-3.7-flash",
    "thinkingmachines/inkling-small": "thinkingmachines/inkling-2-small",
    "x-ai/grok-build-0.1": "x-ai/grok-4.3",
    "xiaomi/mimo-v2.5": "xiaomi/mimo-v2.6-flash",
    "xiaomi/mimo-v2.5-pro": "xiaomi/mimo-v2.6-pro",
    "z-ai/glm-5-turbo": "z-ai/glm-5.2",
    "alibaba/wan-2.6": "google/veo-3.1-lite",
    "alibaba/wan-2.7": "alibaba/wan-3.0",
    "bytedance/seedance-1-5-pro": "google/veo-3.1-lite",
    "kwaivgi/kling-v3.0-pro": "google/veo-3.1-fast",
    "kwaivgi/kling-v3.0-std": "google/veo-3.1-fast",
    "kwaivgi/kling-video-o1": "google/veo-3.1-fast",
    "openai/sora-2-pro": "google/veo-3.1",
}


@pytest.mark.parametrize("dead_id,live_id", sorted(APPROVED_REMAP.items()))
def test_dead_id_resolves_to_approved_target(dead_id: str, live_id: str):
    assert ModelRegistry.get_replacement_model(dead_id) == live_id


def test_no_redirect_chains():
    chained = {
        dead: repl
        for dead, repl in ModelRegistry.UNAVAILABLE_MODELS.items()
        if repl in ModelRegistry.UNAVAILABLE_MODELS
    }
    assert chained == {}, f"UNAVAILABLE_MODELS has multi-hop chains: {chained}"


def test_no_fallback_is_sent_to_the_same_model_as_the_primary():
    """Compare the IDs after redirection: two entries can end up as one model."""
    image_models = ROUTING_TABLE[TaskType.IMAGE_GEN]

    def sent_id(model):
        replacement = ModelRegistry.get_replacement_model(model.value) or model.value
        # Same rule as UnifiedClient.call: an image model is never swapped for a text one.
        new = Model._value2member_map_.get(replacement, model)
        return replacement if (model in image_models) == (new in image_models) else model.value

    same = [m.value for m, fallback in FALLBACK_CHAIN.items() if sent_id(m) == sent_id(fallback)]
    assert same == [], f"a failed call would be retried on the same model: {same}"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model,sent_id,charged_as",
    [
        (Model.ZHIPU_GLM_5_TURBO, "z-ai/glm-5.2", Model("z-ai/glm-5.2")),
        (Model.PHI_4, "google/gemma-3-27b-it", Model.GEMMA_3_27B),
        (Model.CODESTRAL_2508, "mistralai/mistral-large-2512", Model.MISTRAL_LARGE_2512),
        # The replacement is not in Model, so the old price stands in for it.
        (Model.XIAOMI_MIMO_V2_5_PRO, "xiaomi/mimo-v2.6-pro", Model.XIAOMI_MIMO_V2_5_PRO),
        (Model.GPT_5_IMAGE, "openai/gpt-5.4-image-2", Model("openai/gpt-5.4-image-2")),
        # Its registered replacement is a text model, which cannot draw an image.
        (Model.KREA_2_LARGE, "krea/krea-2-large", Model.KREA_2_LARGE),
        (Model.GPT_4O, "openai/gpt-4o", Model.GPT_4O),
    ],
)
async def test_client_calls_the_replacement(monkeypatch, model, sent_id, charged_as):
    client = UnifiedClient(openrouter_api_key="fake")
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))],
        usage=SimpleNamespace(prompt_tokens=1_000_000, completion_tokens=0),
    )
    dispatch = AsyncMock(return_value=completion)
    monkeypatch.setattr(client, "_dispatch", dispatch)

    response = await client.call(model, "hi", bypass_cache=True)

    assert dispatch.await_args.kwargs["model_id"] == sent_id
    assert response.model == charged_as
    assert response.cost_usd == pytest.approx(COST_TABLE[charged_as]["input"])


def test_decomposition_never_picks_a_retired_model():
    """Structured decomposition calls OpenRouter directly, so nothing redirects its model."""
    health: dict[Model, bool] = {}
    selector = ModelSelector(health, routing_service=None, cost_service=CostService(None))

    # Fail each choice in turn, through the preferred list and into the cheapest-model fallback.
    live = [m for m in Model if m.value not in ModelRegistry.UNAVAILABLE_MODELS]
    picked = []
    for _ in live:
        picked.append(selector.decomposition_model(""))
        health[picked[-1]] = False

    assert sorted(m.value for m in picked) == sorted(m.value for m in live)
