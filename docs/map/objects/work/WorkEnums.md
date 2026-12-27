---
type: object
cluster: work
universe: live
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/models.py
---

# TaskType, TaskStatus, ProjectStatus

The three enums that classify a task, a task's state, and a whole run's outcome. One card for the group; the index lists them on one line.

## Why this shape

All are `str, Enum`, so values serialize as plain strings in the saved state.

## Shape

- `TaskType` (13): `code_generation`, `code_review`, `complex_reasoning`, `creative_writing`, `data_extraction`, `summarization`, `evaluation`, `image_generation`, `video_generation`, `mechanism_research`, `modify_file`, `delete_file`, `install_dependency`. Lowercase values.
- `TaskStatus` (5): `pending`, `running`, `completed`, `failed`, `degraded`. Lowercase values.
- `ProjectStatus` (6): `SUCCESS`, `PARTIAL_SUCCESS`, `COMPLETED_DEGRADED`, `BUDGET_EXHAUSTED`, `TIMEOUT`, `SYSTEM_FAILURE`. Uppercase values.
- `RESUMABLE_STATUSES`: the `ProjectStatus` members a run can continue from, `PARTIAL_SUCCESS`, `BUDGET_EXHAUSTED` and `TIMEOUT`.

Citations: `orchestrator/models.py`, `TaskType`; `orchestrator/models.py`, `RESUMABLE_STATUSES`

## Connected to

- **owned-by:** `Task.type`, `Task.status`, `TaskResult.status`, `ProjectState.status`.
- **looks-like-but-is-not:** `orchestrator/engine_core/a2a_protocol.py`, `TaskStatus` is a different enum.

## If you change this

- **Hits:**
  - `TaskType`: `orchestrator/config/routing.json` must gain a key, or no model is chosen for the type. `orchestrator/structured_outputs.py`, `TaskInput` lists the accepted types by hand (six of the thirteen), so the first decomposition path cannot produce any other type. Tests: `tests/test_models.py`, `test_routing_table_has_all_task_types`; `tests/test_phase8_mvos.py`, `test_mvos7_retry_template_covers_all_task_types`.
  - `TaskStatus`: `orchestrator/application/executor.py` treats `COMPLETED` and `DEGRADED` as success; `orchestrator/analysis/progress.py` maps statuses to symbols; `orchestrator/application/resumption_service.py`, `ResumptionService.resume` re-runs only missing, `PENDING` and `FAILED` tasks.
  - `ProjectStatus`: `orchestrator/engine_core/state_coordinator.py`, `StateCoordinator.determine_final_status` chooses it. A new status that should be resumable must be added to `RESUMABLE_STATUSES`, which `orchestrator/application/project_runner.py`, `ProjectRunner.run_project` and `orchestrator/infrastructure/state.py`, `StateManager.find_resumable` both read. Test: `tests/unit/test_audit_wave_c.py`, `test_c3_find_resumable_offers_runs_halted_by_time_or_budget`.
- **Removing or renaming a value** makes saved states that hold the old string unreadable. `StateManager._deserialize_state` logs a warning and returns `None`, so the project starts again instead of raising an error.
- **Does not hit:** the a2a `TaskStatus`.

## Surfaces

| Surface | Role |
|---|---|
| `PipelineExecutor`, `StateCoordinator` | writes |
| `orchestrator/infrastructure/state.py`, progress code | reads |

## See

- Checked against the working tree, which had uncommitted edits to `orchestrator/application/project_runner.py`.
