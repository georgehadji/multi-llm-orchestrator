---
type: process
status: verified
verified: 2027-01-01 at 429d7166
consumes: [JobSpec (orchestrator/policy.py), Budget, BudgetHierarchy]
produces: [Budget, BudgetHierarchy]
---

# charge-run-budget

How the money and time limits of one run are set, reserved, spent, and settled against the cross-run caps.

## Input → Movement → Output

A caller passes a `JobSpec` with a `Budget` to `Orchestrator.run_job`. The limits are copied into the shared `Budget`, each generation call reserves its estimate first, and every paid call charges its real cost. The run ends with the real spend in `Budget.spent_usd` and, if a `BudgetHierarchy` was passed in, in its org, team and job totals.

## Why this shape

- Stages hold one `Budget` object for the life of the `Orchestrator`. Assigning a new one would leave them charging the old one, so limits are applied in place.
- Tasks run in parallel. Checking the balance without reserving would let several calls pass the same check and overrun the cap.
- The settlement is in a `finally` block. Without it, a failed or cancelled run would keep its reservation and hide what it spent.

## Steps

1. `orchestrator/engine.py`, `Orchestrator.run_job` enters `orchestrator/application/run_context.py`, `RunContext.job_scope`, which calls `RunContext.apply_budget`, which calls `orchestrator/budget.py`, `Budget.reset_limits`. Spend goes back to zero, unless the caller passed the shared object itself, in which case nothing changes.
2. `orchestrator/application/project_runner.py`, `ProjectRunner.run_job` calls `orchestrator/application/budget_enforcer.py`, `BudgetEnforcer.enforce_hierarchy_job` with the whole run cap (`spec.budget.max_usd`). `orchestrator/cost.py`, `BudgetHierarchy.can_afford_job` reserves it, or the call raises `BudgetExceededError`. With no hierarchy this step does nothing.
3. Planning calls are charged as `decomposition`, without a reservation: `ProjectRunner._charge_decomposition`, and `orchestrator/application/decomposer_service.py`, `decompose_project` through its `charge_fn`. The architecture-rules calls are the exception: they go through a `BudgetedClient` (step 6) as `decomposition`. `Orchestrator.modify_codebase` charges nothing for its planning call.
4. For each task, `orchestrator/engine_core/stages/generate.py`, `GenerateStage.process` estimates the call and runs `Budget.reserve`. If that returns `False`, the paid call is skipped. On success it runs `Budget.commit_reservation` with the real cost; on failure it runs `Budget.release_reservation`.
5. Critique, design critique, evaluation, validator repair and verbalized sampling call `Budget.charge` after the paid call, with no reservation. They can therefore take the run slightly past its cap.
6. The ARA pipelines, including the verifier, never see the `Budget`. `orchestrator/engine_core/container.py`, `ServiceContainer.build` gives them `orchestrator/application/budgeted_client.py`, `BudgetedClient`, which reserves the estimate, calls, and settles the real cost as `evaluation`. If the estimate does not fit it raises `BudgetExceededError`, and the verifier then lets the output through unchecked.
7. `orchestrator/engine_core/pipeline_runner.py`, `PipelineRunner.execute_all` and `orchestrator/application/resumption_service.py`, `ResumptionService.resume` check `Budget.time_remaining` before each task. A task not started gets no result, so the run ends `TIMEOUT` and can be resumed. A task already running is allowed to finish. `Orchestrator.modify_codebase` does not check the time.
8. In its `finally` block, `ProjectRunner.run_job` takes `spent_usd` minus its value before the run and calls `enforce_hierarchy_job` again. `BudgetHierarchy.charge_job` adds the spend and drops the reservation.

`Orchestrator.run_project` follows steps 1 and 3 to 7 only. It never touches the hierarchy. Without its own `budget` argument it also keeps the spend of earlier runs on the same `Orchestrator`. The clock always starts again: `RunContext.reset` and `RunContext.job_scope` call `Budget.restart_clock`.

## If you change this

- **Hits:** [Budget](../objects/money/Budget.md), [BudgetHierarchy](../objects/money/BudgetHierarchy.md). A new paid call must charge the budget itself, or get a `BudgetedClient`; nothing above it does that.
- **Does not hit:** [CostPredictor](../objects/money/CostPredictor.md), [CostForecaster](../objects/money/CostForecaster.md) and `BudgetEnforcer.record_cost`, which no run reaches.
- Tests: `tests/unit/test_audit_wave_a_review.py`, `test_r1_run_job_applies_spec_budget_to_the_shared_budget`; `tests/unit/test_audit_b6_b7.py`, `test_parallel_tasks_cannot_overrun_the_cap`; `tests/unit/test_audit_wave_b.py`, `test_b3_failed_or_cancelled_run_settles_spend_and_reservation`; `tests/integration/test_audit_budget_and_limits.py`.

## Surfaces

| Surface | Role |
|---|---|
| `Orchestrator.run_job`, `ProjectRunner.run_job` | starts and settles |
| stages, evaluator, validator | charges |
