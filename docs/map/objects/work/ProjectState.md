---
type: object
cluster: work
universe: live
status: verified
verified: 2026-12-27 at f56eaecb
entity: orchestrator/models.py
---

# ProjectState

The whole run in one serializable object: description, criteria, budget, tasks, results and status. It is what gets saved and resumed.

## Why this shape

Resume needs everything in one blob. All nine fields are written and read back by `_state_to_dict` and `_state_from_dict`, so nothing is dropped at this level. The [Task](Task.md) and [TaskResult](TaskResult.md) objects inside it do lose fields.

## Shape

- `project_description`, `success_criteria`, `budget: Budget | None`.
- `tasks: dict[str, Task]`, `results: dict[str, TaskResult]`.
- `api_health: dict[str, bool]`, `status = PARTIAL_SUCCESS`, `execution_order: list[str]`.
- `policies: PolicySet | None = None`: the rules the run started with. `ProjectRunner.run_project` puts them back in force on resume, unless the caller gives new ones.
- There is no `project_id` field. The id is the key in the `projects` table, passed separately to `StateManager.save_project`.

Citations: `orchestrator/models.py`, `ProjectState`; `orchestrator/infrastructure/state.py`, `_state_to_dict`

## Connected to

- **owns:** [Task](Task.md), [TaskResult](TaskResult.md), a [Budget](../money/Budget.md), a `ProjectStatus` ([WorkEnums](WorkEnums.md)).
- **owned-by:** returned by `orchestrator/engine.py`, `Orchestrator.run_project` and `Orchestrator.run_job`.
- **joins:** built by `orchestrator/engine_core/state_coordinator.py`, `StateCoordinator.make_state`; stored by `orchestrator/infrastructure/state.py`, `StateManager.save_project` and read by `StateManager.load_project`.
- **looks-like-but-is-not:** `BudgetHierarchy` is cross-run and is not stored here.

## If you change this

- **Hits:** `_state_to_dict` and `_state_from_dict`; `StateCoordinator.make_state`, which names each field; `orchestrator/application/project_runner.py`, `ProjectRunner.run_project`; `orchestrator/application/resumption_service.py`, `ResumptionService.resume`; `orchestrator/output_writer.py`, `_write_summary_json`.
- **Does not hit:** `Verdict` and `BudgetHierarchy`. `StateManager.save_checkpoint` also takes this object, but only tests call it, so the `checkpoints` table has no live writer.
- **Old saves:** a new required field makes `_state_from_dict` fail. `StateManager._deserialize_state` then logs a warning and returns `None`, and the run starts from the beginning instead of resuming. Give a new field a default and read it with `d.get`. `policies` is the exception: if it cannot be read, `PolicyError` is raised, so a project never resumes without its rules.
- **None budget:** the type allows `budget=None`, but `_state_to_dict` reads the budget without a check, so such a state cannot be saved.
- Tests: `tests/unit/test_audit_wave_c.py`, `test_c2_project_runner_wires_a_partial_state_save`; `tests/integration/test_project_runner.py`, `test_run_project_resumes_partial_state`; `tests/integration/test_audit_policy_and_health.py`, `test_resumed_project_keeps_its_policies`.

## Surfaces

| Surface | Role |
|---|---|
| `StateCoordinator`, `ProjectRunner`, `ResumptionService` | writes |
| `orchestrator/infrastructure/state.py` | reads and writes |
| `orchestrator/output_writer.py`, `orchestrator/entrypoints/cli_dispatch.py` | reads |

## See

- Process: [save-and-resume-run](../../processes/save-and-resume-run.md)
