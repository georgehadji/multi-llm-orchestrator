---
type: object
cluster: routing
universe: live
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/domain/model_registry.py
---

# ModelRegistry

A class of model-id string constants, tier sets, timeouts and a cost table, with lookup classmethods. The main run does not use it; the reasoning pipelines and the audit scripts do.

## Why this shape

Written to stop model id strings being scattered around the code. Its header calls it the "single source of truth" for models, timeouts and costs. In practice a run takes its models and prices from [Model](Model.md) and `orchestrator/config/`. The code wins.

## Shape

- Constants such as `QWEN_3_CODER`, `DEEPSEEK_V4_PRO`, `CLAUDE_SONNET_5`. `GPT_5_CODEX` is assigned twice with the same value.
- `UNAVAILABLE_MODELS`: dead id to live replacement.
- `TIMEOUT_CONFIG` by prefix, `MODEL_TIMEOUT_OVERRIDES` per model, `COST_TABLE`, `MODEL_MAX_TOKENS`.
- Tier sets: `CODING_SPECIALISTS`, `REASONING_MODELS`, `BUDGET_MODELS`, `PREMIUM_MODELS`, `LONG_CONTEXT_MODELS`, `MULTIMODAL_MODELS`.
- Classmethods: `get_timeout`, `get_cost`, `is_valid_model`, `get_replacement_model`, `is_reasoning_model`, and others.

Citations: `orchestrator/domain/model_registry.py`, `ModelRegistry`

## Connected to

- **owned-by:** imported through the root shim `orchestrator/model_registry.py` by `orchestrator/phase_aware_models.py`, whose `PhaseAwareModelSelector` is used by `orchestrator/reasoning/ara_pipelines.py`. `orchestrator/application/critique_cycle.py` imports it too, but nothing in `orchestrator/` constructs `CritiqueCycle`.
- **looks-like-but-is-not:** `orchestrator/models.py`, `Model` and its `COST_TABLE`; and `orchestrator/agent_model_registry.py`, which maps agent roles to models.

## If you change this

- **Hits:** `orchestrator/phase_aware_models.py` for the id constants; the audit scripts `scripts/audit_openrouter_models.py` and `scripts/validate_models.py`; tests `tests/unit/test_openrouter_model_audit.py` and `tests/unit/test_openrouter_dead_id_remap.py`.
- **Does not hit:** `ROUTING_TABLE`, `FALLBACK_CHAIN`, or the prices a run charges.
- **An `UNAVAILABLE_MODELS` entry reroutes nothing.** No production caller of `get_replacement_model` was found. To stop routing to a dead model, change `orchestrator/config/routing.json` and `orchestrator/config/fallbacks.json`.
- **Its prices differ from the charged ones.** On 2026-12-26 it shared 54 ids with `orchestrator/models.py`, `COST_TABLE`, and 20 of them had a different price.
- **`is_valid_model` is narrow:** it is true only for ids in this class's own `COST_TABLE`, so most routable models return `False`.

## Surfaces

| Surface | Role |
|---|---|
| `orchestrator/phase_aware_models.py` | reads |
| audit scripts, tests | reads |
