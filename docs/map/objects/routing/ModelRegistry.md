---
type: object
cluster: routing
universe: live
status: verified
verified: 2026-12-27 at f56eaecb
entity: orchestrator/domain/model_registry.py
---

# ModelRegistry

A class of model-id string constants, tier sets, timeouts and a cost table, with lookup classmethods. A run uses one part of it, the table that replaces retired model ids. The reasoning pipelines and the audit scripts use the rest.

## Why this shape

Written to stop model id strings being scattered around the code. Its header calls it the "single source of truth" for models, timeouts and costs. In practice a run takes its models and prices from [Model](Model.md) and `orchestrator/config/`, and only `UNAVAILABLE_MODELS` from here. The code wins.

## Shape

- Constants such as `QWEN_3_CODER`, `DEEPSEEK_V4_PRO`, `CLAUDE_SONNET_5`. `GPT_5_CODEX` is assigned twice with the same value.
- `UNAVAILABLE_MODELS`: dead id to live replacement, in one hop. A replacement may not be a key itself.
- `TIMEOUT_CONFIG` by prefix, `MODEL_TIMEOUT_OVERRIDES` per model, `COST_TABLE`, `MODEL_MAX_TOKENS`.
- Tier sets: `CODING_SPECIALISTS`, `REASONING_MODELS`, `BUDGET_MODELS`, `PREMIUM_MODELS`, `LONG_CONTEXT_MODELS`, `MULTIMODAL_MODELS`.
- Classmethods: `get_timeout`, `get_cost`, `is_valid_model`, `get_replacement_model`, `is_reasoning_model`, and others.

Citations: `orchestrator/domain/model_registry.py`, `ModelRegistry`

## Connected to

- **owned-by:** imported through the root shim `orchestrator/model_registry.py` by `orchestrator/phase_aware_models.py`, whose `PhaseAwareModelSelector` is used by `orchestrator/reasoning/ara_pipelines.py`. `orchestrator/application/critique_cycle.py` imports it too, but nothing in `orchestrator/` constructs `CritiqueCycle`.
- **joins, in a run:** `orchestrator/infrastructure/llm_client.py`, `UnifiedClient.call` and `orchestrator/infrastructure/video_client.py`, `VideoGenClient.generate` call `get_replacement_model` before they send a request.
- **looks-like-but-is-not:** `orchestrator/models.py`, `Model` and its `COST_TABLE`; and `orchestrator/agent_model_registry.py`, which maps agent roles to models.

## If you change this

- **Hits:** `orchestrator/phase_aware_models.py` for the id constants; the audit scripts `scripts/audit_openrouter_models.py` and `scripts/validate_models.py`; tests `tests/unit/test_openrouter_model_audit.py` and `tests/unit/test_openrouter_dead_id_remap.py`.
- **Does not hit:** `ROUTING_TABLE`, `FALLBACK_CHAIN`, or the prices a run charges.
- **An `UNAVAILABLE_MODELS` entry reroutes live calls.** Every call through the two clients above goes to the replacement, with one exception: `UnifiedClient.call` never replaces an image model with a `Model` member that is not one, or the reverse. [Model](Model.md) says how such a call is charged.
- **Calls it does not reroute:** `orchestrator/structured_outputs.py`, `StructuredClient`, which the first decomposition path uses, and `orchestrator/infrastructure/image_client.py`, `ImageGenClient`. Both call OpenRouter directly.
- **A new entry can undo a fallback.** If a model and its entry in `orchestrator/config/fallbacks.json` end up as the same id, a failed call is retried on the same model. The test `test_no_fallback_is_sent_to_the_same_model_as_the_primary` checks this.
- **Its prices differ from the charged ones.** On 2026-12-27 it shared 54 ids with `orchestrator/models.py`, `COST_TABLE`, and 20 of them had a different price.
- **`is_valid_model` is narrow:** it is true only for ids in this class's own `COST_TABLE`, so most routable models return `False`.

## Surfaces

| Surface | Role |
|---|---|
| `UnifiedClient`, `VideoGenClient` | reads `UNAVAILABLE_MODELS` |
| `orchestrator/phase_aware_models.py` | reads |
| audit scripts, tests | reads |
