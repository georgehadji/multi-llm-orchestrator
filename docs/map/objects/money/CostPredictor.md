---
type: object
cluster: money
universe: ghost
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/cost.py
---

# CostPredictor

Predicts the cost of one call for a (model, task type) pair from a moving average of past costs, falling back to a static estimate. `Orchestrator` accepts one, but no run feeds it or asks it anything.

## Why this shape

An exponential moving average per pair adapts to real spend without storing history. With no data it falls back to `COST_TABLE` and typical token counts, so `predict` never has to fail.

## Shape

- `__init__(alpha=0.1)`; `alpha` must be in (0, 1].
- `record` ignores zero or negative costs, so cache hits do not drag the average down.
- `predict` returns the average if present, else `_static_estimate`.
- `cheapest_model` skips candidates that predict zero.
- The averages live in `_ema` in memory only. Nothing saves them.

Citations: `orchestrator/cost.py`, `CostPredictor`

## Why ghost

- `orchestrator/engine_core/container.py`, `ServiceContainer.build` stores the `cost_predictor` argument but does not pass it to the planner it builds.
- No production caller of `CostPredictor.record` was found.
- `orchestrator/application/budget_enforcer.py`, `BudgetEnforcer` would use one, but nothing in `orchestrator/` constructs that class. It also calls `predict_task_cost` and `predict_remaining_tasks`, which `CostPredictor` does not have.

## Connected to

- **joins:** `orchestrator/planner.py`, `ConstraintPlanner._estimate_typical_cost` uses it when given one; [CostForecaster](CostForecaster.md) calls `predict` and `cheapest_model`.
- **looks-like-but-is-not:** the pre-call estimate a run really uses, `orchestrator/engine_core/stages/generate.py`, `GenerateStage`, which calls `estimate_cost` from `orchestrator/models.py`.

## If you change this

- **Hits:** `ConstraintPlanner._estimate_typical_cost` and `CostForecaster`, neither of which a run reaches.
- **Does not hit:** `Budget`, `BudgetHierarchy`, or the model a run picks.
- **Wrong import path:** the type-only import in `orchestrator/engine_core/container.py` names a `cost_predictor` module that does not exist. It is under `TYPE_CHECKING`, so it does no harm at run time.

## Surfaces

| Surface | Role |
|---|---|
| `Orchestrator`, `ServiceContainer` | holds it, never reads it |

## See

- Checked against the working tree, which had uncommitted edits to `orchestrator/engine_core/container.py`.
