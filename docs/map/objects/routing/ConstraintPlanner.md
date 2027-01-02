---
type: object
cluster: routing
universe: leftover
status: verified
verified: 2026-12-27 at f56eaecb
entity: orchestrator/planner.py
---

# ConstraintPlanner

Picks a model for a task by filtering on health, policy, capability, budget and rate limits, then scoring the survivors. The container builds it, but its selection methods are only called from tests. A run uses it as a holder of model profiles.

## Why this shape

Selection is split into filters plus a pluggable optimization backend (`GreedyBackend` by default) so a different strategy can be swapped in, with an optional shadow backend for comparison. `replan` is meant to replace the static `FALLBACK_CHAIN`.

## Shape

- Constructor: `profiles`, `policy_engine`, `api_health`, optional `backend`, `cost_predictor`, `shadow_backend`.
- `select_model`, `select_reviewer` (cross-provider first), `replan`.
- Five filters in `_apply_filters`: API health, policy, capability for the task type, budget, rate limit.
- `_estimate_typical_cost` uses `CostPredictor` when it has learned data, else token-count pricing.
- `_score` is quality times trust, divided by estimated cost plus a small constant.

Citations: `orchestrator/planner.py`, `ConstraintPlanner`

## Which code picks the model in a run

1. `orchestrator/engine_core/pipeline_executor.py`, `PipelineExecutor.execute` and `orchestrator/engine_core/stages/generate.py`, `GenerateStage.process` use `task.preferred_model`, else `orchestrator/model_selector.py`, `ModelSelector.select`: the first healthy model the job's policies accept for the task type.
2. If that call fails, `GenerateStage` tries one hop of `FALLBACK_CHAIN`, or another permitted model when a policy refuses that one.
3. If the score is low, `EnhancedSelfConsistencyStage` retries with the `FALLBACK_CHAIN` entry.
4. The reviewer comes from `orchestrator/engine_core/utilities.py`, `_select_reviewer`.
5. Decomposition uses `ModelSelector.decomposition_model`, which reads `DECOMPOSITION_MODELS` in `orchestrator/domain/step_models.py`.
6. Whatever was picked, `orchestrator/infrastructure/llm_client.py`, `UnifiedClient.call` sends the replacement if [ModelRegistry](ModelRegistry.md) lists the model as retired.

## Connected to

- **owns:** a `RateLimitTracker`. Nothing records into it: `orchestrator/engine.py`, `Orchestrator._record_success` looks for the tracker on `ProjectPlanner`, which has none, and swallows the error.
- **owned-by:** `orchestrator/engine_core/container.py`, `ServiceContainer`, which builds it without a `cost_predictor`.
- **joins:** `Orchestrator._apply_warm_start` and `orchestrator/agents/pool.py` read its `_profiles`, a map of `orchestrator/policy.py`, `ModelProfile`.
- **looks-like-but-is-not:** `orchestrator/application/fallback_handler.py`, `FallbackHandler` has methods with the same names, but nothing in `orchestrator/` constructs it. `ProjectPlanner` orders tasks and picks no model.

## If you change this

- **Hits:** `tests/unit/test_planner.py` and `tests/integration/test_acr_parity.py`; and, for `_profiles` only, the readers above.
- **Does not hit:** the model chosen at run time, so the filters here do not constrain a run. A job's policies are applied by `orchestrator/application/policy_guard.py`, `PolicyGuard`. The `ORCH_ACR_BACKEND` setting swaps this planner's backend, so it does not change a run's choice either.
- **Caveat:** a search for `select_model(`, `select_reviewer(` and `.replan(` found no production callers. A call through a dynamic name would not show.

## Surfaces

| Surface | Role |
|---|---|
| `orchestrator/engine.py`, `orchestrator/agents/pool.py` | reads `_profiles` |
| tests | calls the selection methods |

## See

- [Model](Model.md), [CostPredictor](../money/CostPredictor.md)
