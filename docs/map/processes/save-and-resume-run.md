---
type: process
status: verified
verified: 2026-12-27 at f56eaecb
consumes: [ProjectState, Task, TaskResult, Budget]
produces: [ProjectState]
---

# save-and-resume-run

How a run is written to disk after every task, and how a later run with the same project id continues from it.

## Input → Movement → Output

The input is the set of results so far. After each task the runner builds a `ProjectState` and writes it as one JSON blob, and at the end it writes the state again with its final status. A later `run_project` call with the same project id reads the blob and, if the status allows it, runs only the tasks that are missing, pending or failed.

## Why this shape

- Each partial save has status `PARTIAL_SUCCESS`, which is resumable, so a crash leaves something to continue from.
- Saves are serialized by a lock and each takes a fresh snapshot. Otherwise a slow older save could overwrite a newer one.
- An unreadable blob gives `None`, not an error, so a damaged save cannot block a project. The cost is that an incompatible change to the format silently restarts the run and pays for it again. Unreadable policies are the exception: they raise `PolicyError` and the project is not resumed.

## Steps

1. `orchestrator/engine_core/pipeline_runner.py`, `PipelineRunner.execute_all` calls its `persist_fn` after every task. A failed save is logged and the run goes on.
2. `orchestrator/application/project_runner.py`, `ProjectRunner.run_project` supplies that function (`_save_partial`). It builds the state through `orchestrator/engine_core/state_coordinator.py`, `StateCoordinator.make_state` and calls `orchestrator/infrastructure/state.py`, `StateManager.save_project`.
3. `_state_to_dict` turns the state into JSON. Fields that `_task_to_dict`, `_result_to_dict` and `_budget_to_dict` do not name are lost here.
4. After the last task, `StateCoordinator.determine_final_status` sets the status and `ProjectRunner.run_project` saves again.
5. On the next run, `ProjectRunner.run_project` calls `StateManager.load_project` and puts the saved policies back in force, unless the caller gives new ones. If the status is not in `RESUMABLE_STATUSES` (`orchestrator/models.py`), the project starts from the beginning.
6. Otherwise `orchestrator/application/resumption_service.py`, `ResumptionService.resume` copies the saved spend into the live `Budget`, keeps the new run's limits, and runs the remaining tasks one after another. `DEGRADED` tasks are not run again. Once the time limit is used up it starts no more tasks.
7. The resumed state is saved once, after all remaining tasks. A crash during a resume loses the tasks that resume had finished.

## If you change this

- **Hits:** [ProjectState](../objects/work/ProjectState.md), [Task](../objects/work/Task.md), [TaskResult](../objects/work/TaskResult.md), [AttemptRecord](../objects/work/AttemptRecord.md), [Budget](../objects/money/Budget.md), and `RESUMABLE_STATUSES` on [WorkEnums](../objects/work/WorkEnums.md).
- **Does not hit:** `StateManager.save_checkpoint` and the `checkpoints` table, which only tests use; `orchestrator/infrastructure/state_migration.py`, which no module imports.
- Tests: `tests/unit/test_audit_wave_c.py`, `test_c2_pipeline_runner_persists_after_each_task` and `test_c3_resume_gate_resumes_a_timed_out_run`; `tests/integration/test_resumption_service.py`; `tests/unit/test_resume_time_accounting.py`.

## Surfaces

| Surface | Role |
|---|---|
| `ProjectRunner.run_project` | saves, and decides to resume |
| `ResumptionService` | runs the remaining tasks |
| `orchestrator/entrypoints/cli_dispatch.py` | offers resumable projects, starts `--resume` |
