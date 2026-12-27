---
type: object
cluster: routing
universe: live
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/models.py
---

# Model, with ROUTING_TABLE, FALLBACK_CHAIN and COST_TABLE

The enum of every routable LLM id, plus the three tables that say which model runs which task type, what replaces it on failure, and what it costs.

## Why this shape

`orchestrator/models.py` may not do I/O at import (rule 2 of the root `CLAUDE.md`), so the JSON-backed tables are built on first access by a module `__getattr__` and then cached in module globals. `COST_TABLE` is not JSON-backed. It is a literal in the same file.

## Shape

- `Model(Enum)`: values are `provider/name` strings. Retired free-tier members keep a leading underscore.
- `PROVIDER_MAP` (prefix to provider) and `get_provider(model)`. An unknown prefix falls back to a name guess, then to `openrouter`.
- `ROUTING_TABLE`: task type to an ordered list of models, from `orchestrator/config/routing.json`.
- `FALLBACK_CHAIN`: model to one model, from `orchestrator/config/fallbacks.json`.
- `COST_TABLE`: dollars per million input and output tokens. Every member has an entry today.
- Ids in the JSON that are not enum members are dropped without a warning.

Citations: `orchestrator/models.py`, `Model`; `orchestrator/models.py`, `_build_routing_table`; `orchestrator/models.py`, `COST_TABLE`

## Connected to

- **joins, routing:** `orchestrator/domain/services/config_services.py`, `RoutingService.get_models_for_task` reads the JSON through its own adapter, not `ROUTING_TABLE`, and `orchestrator/model_selector.py`, `ModelSelector` uses it for the live choice. `orchestrator/engine_core/utilities.py`, `_select_reviewer` uses `ROUTING_TABLE`.
- **joins, fallback:** `orchestrator/engine_core/stages/generate.py`, `orchestrator/engine_core/stages/self_consistency.py`, `orchestrator/application/decomposer.py` and `_select_reviewer` read `FALLBACK_CHAIN`.
- **joins, price:** `cost_rates` and `estimate_cost` in the same file (estimates and reservations); `orchestrator/domain/services/config_services.py`, `CostService.get_cost` (the real charge, called by `orchestrator/infrastructure/llm_client.py`); `orchestrator/application/model_profile_builder.py` (profiles).
- **looks-like-but-is-not:** [ModelRegistry](ModelRegistry.md), which holds model ids as plain strings with its own `COST_TABLE`. `orchestrator/cost_optimization/streaming_validator.py` has its own list named `FALLBACK_CHAIN`.

## If you change this

- **Hits, new model:** the enum, `COST_TABLE`, and the two JSON files if it should be routed. A model without a price is estimated at 5 and 20 dollars per million tokens by `estimate_cost`, but `CostService.get_cost` charges it at 0, so its real spend never counts against the budget.
- **Hits, new decomposition model:** `orchestrator/model_selector.py`, `_RELIABLE_DECOMPOSITION_MODELS`. Decomposition does not read the routing table.
- **Hits, removed model:** saved state stores `model_used` as `Model.value`. `orchestrator/infrastructure/state.py`, `_result_from_dict` falls back to `GPT_4O_MINI` for an unknown value, so an old result then names the wrong model.
- **Does not hit:** `ModelRegistry`. Adding a model or changing a price here does not change it there.
- Tests: `tests/test_models.py`, `test_cost_table_has_all_models`; `tests/unit/test_hunt_t11_core_architecture.py`, `test_c1_cost_service_bills_from_cost_table`; `tests/unit/test_cost_table_pricing_sync.py`; `tests/unit/test_vfm_routing.py`; `tests/unit/test_hunt_routing_json_config_drift.py`; `tests/test_bug_regression.py`, `test_all_routing_table_primaries_have_fallback`.

## Surfaces

| Surface | Role |
|---|---|
| `ModelSelector`, stages, `CostService` | reads |
| `orchestrator/config/routing.json`, `orchestrator/config/fallbacks.json` | source of the two JSON tables |

## See

- Checked against the working tree, which had uncommitted edits to `orchestrator/engine_core/stages/self_consistency.py`.
