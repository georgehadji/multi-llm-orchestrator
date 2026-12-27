---
type: object
cluster: money
universe: ghost
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/cost.py
---

# CostForecaster (with ForecastReport and RiskLevel)

A static pre-flight estimator that projects total cost and time for a task list and labels the risk against a budget.

## Why this shape

It is a stateless static method that takes a `CostPredictor`, so it adds no state to the engine. Risk is the ratio of estimated total to `budget.max_usd`: 0.8 or more is HIGH, 0.5 or more is MEDIUM, else LOW.

## Shape

- `forecast(tasks, profiles, predictor, budget=None)` returns a `ForecastReport`.
- Per task it uses the cheapest model, then generation cost, review cost and an `_EVAL_OVERHEAD` of 0.15.
- `ForecastReport` is frozen and has `will_exceed_budget`; `RiskLevel` has LOW, MEDIUM, HIGH.

Citations: `orchestrator/cost.py`, `CostForecaster.forecast`

## Why ghost

A search for `CostForecaster` and `.forecast(` across `orchestrator/` and `tests/` found no call site outside `orchestrator/cost.py`. A dynamic call would not show up. Do not rely on it being exercised.

## Connected to

- **owns / owned-by:** none found.
- **joins:** takes [CostPredictor](CostPredictor.md), [Task](../work/Task.md) and [Budget](Budget.md).
- **looks-like-but-is-not:** the estimate passed to `BudgetHierarchy.can_afford_job` is the job's `budget.max_usd`, not a `ForecastReport`.

## If you change this

- **Hits:** nothing found.
- **Does not hit:** any charge or reservation path.

## Surfaces

| Surface | Role |
|---|---|
| none found | none |
