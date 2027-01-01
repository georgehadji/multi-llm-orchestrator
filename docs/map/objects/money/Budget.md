---
type: object
cluster: money
universe: live
status: verified
verified: 2027-01-01 at 429d7166
entity: orchestrator/budget.py
---

# Budget

The per-run spend and time tracker. Concurrent tasks reserve, then charge, against it.

## Why this shape

It has async behaviour (an `asyncio.Lock` and a reserve, commit, release pattern), so it lives outside `orchestrator/models.py`, which must stay pure data and only re-exports it. The lock is created in `__post_init__` to avoid a race on lazy creation.

Pipeline stages keep a reference to one `Budget` for the life of the `Orchestrator`. A new run therefore changes that object in place through `reset_limits`. Assigning a new `Budget` would leave the stages charging the old one.

## Shape

- Caps: `max_usd=8.0`, `max_time_seconds=5400.0`.
- Spend: `spent_usd`, private `_reserved_usd`, `phase_spent`, `phase_tokens`, `start_time`, `original_start_time`.
- `BUDGET_PARTITIONS` holds the share of the cap per phase, as fractions: decomposition 0.05, generation 0.45, cross_review 0.25, evaluation 0.15, reserve 0.10.
- Methods: `charge`, `reserve`, `commit_reservation`, `release_reservation`, `reset_limits`, `restart_clock`, `time_remaining`, `can_afford`, `phase_remaining`, `track_tokens`.

Citations: `orchestrator/budget.py`, `Budget`; `orchestrator/budget.py`, `BUDGET_PARTITIONS`

## Connected to

- **owned-by:** `orchestrator/application/run_context.py`, `RunContext` during a run; [ProjectState](../work/ProjectState.md) when saved.
- **joins, the live charge sites:**
  - `orchestrator/engine_core/stages/generate.py`, `GenerateStage.process` (reserves first, phase `generation`).
  - `orchestrator/engine_core/validator.py` (`generation`).
  - `orchestrator/engine_core/stages/critique.py`, `CritiqueStage` (`critique`).
  - `orchestrator/engine_core/stages/design_critique.py` (`cross_review`).
  - `orchestrator/application/evaluator.py` (`evaluation`).
  - `orchestrator/application/budgeted_client.py`, `BudgetedClient` (reserves first, `evaluation`), for the ARA pipelines and their verifier; also for the architecture rules (`decomposition`).
  - `orchestrator/application/verbalized_sampling.py` (`verbalized_sampling`).
  - `orchestrator/engine.py` and `orchestrator/application/project_runner.py`, `ProjectRunner._charge_decomposition` (`decomposition`).
- **looks-like-but-is-not:** [BudgetHierarchy](BudgetHierarchy.md) (cross-run, synchronous). Both can be active.

## If you change this

- **Hits:** the charge sites above; `reset_limits`, which must clear any new spend field; `orchestrator/infrastructure/state.py`, `_budget_to_dict` and `_budget_from_dict`; `orchestrator/application/resumption_service.py`, `ResumptionService._restore_budget`, which copies fields one by one.
- **Does not hit:** `BudgetHierarchy` caps. Also not `orchestrator/application/budget_enforcer.py`, `BudgetEnforcer.record_cost`: nothing in `orchestrator/` constructs a `BudgetEnforcer`, and only its static methods run.
- **Phase names are written in three places:** `BUDGET_PARTITIONS` and the defaults of `phase_spent` and `phase_tokens`. `charge` skips a phase that is not a key of `phase_spent`, so a phase added only to the partitions records nothing. `critique` and `verbalized_sampling` charges already raise `spent_usd` without raising any phase.
- **Phase shares stop nothing.** The live check is `max_usd` in `reserve`. `orchestrator/engine.py`, `Orchestrator._check_phase_budget` only logs, and no caller was found.
- **On resume:** `spent_usd`, `phase_spent` and the active run time come back. `phase_tokens` and `_reserved_usd` are not saved. The saved `max_usd` and `max_time_seconds` are ignored; the new run's caps apply.
- **The clock is per run.** `RunContext.reset` and `RunContext.job_scope` restart it, and a resume then sets it back to the saved active time. A resumed run whose time is used up starts no task until the limit is raised.
- **`phase_tokens` stays at zero:** no caller of `track_tokens` was found.
- Tests: `tests/test_budget.py`; `tests/unit/test_audit_wave_a_review.py`, `test_r1_per_call_budget_resets_the_shared_budget_in_place`; `tests/unit/test_resume_time_accounting.py`; `tests/integration/test_resumption_service.py`; `tests/integration/test_audit_budget_and_limits.py`.

## Surfaces

| Surface | Role |
|---|---|
| stages, evaluator, validator, decomposition | writes (charge) |
| `RunContext.apply_budget` | writes (new limits) |
| `orchestrator/infrastructure/state.py` | reads and writes |
| `orchestrator/output_writer.py` | reads (`to_dict`) |

## See

- Processes: [charge-run-budget](../../processes/charge-run-budget.md), [save-and-resume-run](../../processes/save-and-resume-run.md)
