---
type: object
cluster: money
universe: ghost
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/infrastructure/token_budget.py
---

# TokenBudgetManager

Splits a token allowance across conversation turns (equal, weighted or dynamic). It counts tokens, not dollars.

## Why this shape

A separate manager with `AllocationStrategy`, `TurnAllocation` and `BudgetStats`, plus module-level helpers.

## Shape

- `allocate_budget`, `record_usage`, `get_remaining_budget`, `get_stats`, `reset`.
- `get_token_budget_manager` returns a shared instance.

Citations: `orchestrator/infrastructure/token_budget.py`, `TokenBudgetManager`

## Why ghost

A search for `TokenBudgetManager` and `get_token_budget_manager` across `orchestrator/` and `tests/` found only the defining file and one test that checks the shim. The root `orchestrator/token_budget.py` is a re-export shim, not a copy.

## Connected to

- **owns / owned-by:** none.
- **looks-like-but-is-not:** `orchestrator/cost_optimization/token_budget.py`, `TokenBudget` (output-token ceilings per phase), and [Budget](Budget.md) (dollars and time). Neither is connected to this manager.

## If you change this

- **Hits:** the shim test, `tests/unit/test_hunt_t10_cost_optimization.py`, `test_c1_root_token_budget_is_canonical`.
- **Does not hit:** any spend cap. Changing it cannot change what a run is allowed to spend.

## Surfaces

| Surface | Role |
|---|---|
| `tests/unit/test_hunt_t10_cost_optimization.py` | reads |
