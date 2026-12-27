---
type: object
cluster: money
universe: live
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/cost.py
---

# BudgetHierarchy

Cross-run spending caps at three levels: org, team and job. The tightest cap wins. It is active only when a caller passes one to `Orchestrator`; nothing in `orchestrator/` constructs it outside docstrings.

## Why this shape

Per-run `Budget` cannot stop spend across many runs, so this class keeps running totals, optionally in SQLite, and reserves estimated cost up front so concurrent jobs see each other's pending spend.

## Shape

- Constructor: `org_max_usd`, `team_budgets`, `job_budgets`, optional `db_path`.
- Spent: `_org_spent`, `_team_spent`, `_job_spent`, loaded from the database when `db_path` is set.
- Reservations are in memory only: `_reserved_usd`, `_team_reserved`, `_reservations`, `_anon_reservations`.
- Flow: `can_afford_job` checks and reserves; `charge_job` settles; `release_reservation` cancels.
- Synchronous, no lock. Its docstring says it does not replace the per-run `Budget`.

Citations: `orchestrator/cost.py`, `BudgetHierarchy`

## Connected to

- **owned-by:** passed to `orchestrator/engine.py`, `Orchestrator` as `budget_hierarchy` and held by `orchestrator/engine_core/container.py`, `ServiceContainer`.
- **joins:** `orchestrator/application/budget_enforcer.py`, `BudgetEnforcer.enforce_hierarchy_job` does both the check and the charge. `orchestrator/application/project_runner.py`, `ProjectRunner.run_job` calls it before the run and again in a `finally` block, so success, error and cancellation all settle.
- **looks-like-but-is-not:** [Budget](Budget.md). `orchestrator/costing/core.py` is a re-export shim of this module.

## If you change this

- **Hits:** `enforce_hierarchy_job` and `ProjectRunner.run_job`. `ProjectRunner.run_project` also reads the private `_org_max` as the daily cap for `orchestrator/application/unattended_guard.py`, `UnattendedGuard`, so renaming it silently removes that cap from the check.
- **Hits, storage:** the `budget_hierarchy` table is created in two places with the same two columns: `orchestrator/cost.py` and `orchestrator/infrastructure/database_manager.py`.
- **Does not hit:** `Budget` and `ProjectState`; it is not saved there. A plain `run_project` call never reserves or charges it. Only `run_job` does.
- **Side effect in a query:** `can_afford_job` reserves when it returns `True`. A caller that never calls `charge_job` or `release_reservation` holds the reservation for the life of the process.
- Tests: `tests/unit/test_audit_wave_b.py`, `test_b4_job_cap_counts_inflight_reservations`; `tests/unit/test_hunt_p3_money.py`; `tests/unit/test_hunt_t1_money.py`; `tests/test_budget_hierarchy_persistence.py`.

## Surfaces

| Surface | Role |
|---|---|
| `BudgetEnforcer.enforce_hierarchy_job` | reads and writes |
| `ProjectRunner` | calls the enforcer, reads `_org_max` |

## See

- Process: [charge-run-budget](../../processes/charge-run-budget.md)
- Checked against the working tree, which had uncommitted edits to `orchestrator/engine.py`, `orchestrator/engine_core/container.py` and `orchestrator/application/project_runner.py`.
