---
type: object
cluster: work
universe: live
status: verified
verified: 2026-12-27 at a7ebfbc8
entity: orchestrator/models.py
---

# Task

One unit of work the engine sends to an LLM: a prompt plus its type, dependencies, thresholds and retry limits.

## Why this shape

A plain mutable dataclass with no behaviour, because `orchestrator/models.py` must stay pure data (rule 2 of the root `CLAUDE.md`).

## Shape

- Required: `id`, `type: TaskType`, `prompt`.
- Run control: `context`, `dependencies`, `acceptance_threshold=0.85`, `max_iterations=3`, `max_output_tokens=1500`, `status=PENDING`, `hard_validators`.
- App Builder fields: `target_path`, `module_name`, `tech_context`, `target_language`.
- Routing and mode fields: `preferred_model`, `revision_context`, `mode` (`""` means STANDARD), `design_variant`.

A comment in the class says type-specific defaults are set by `TaskFactory.create`. Nothing calls it. Live tasks are built from the LLM's decomposition reply, which supplies the threshold (default 0.85); `max_output_tokens` follows the task type (`orchestrator/domain/task_factory.py`, `max_output_tokens`). Tasks from the API server stay at 1500. The code wins.

Citations: `orchestrator/models.py`, `Task`

## Connected to

- **owns:** nothing. It points at `TaskType` and `TaskStatus` ([WorkEnums](WorkEnums.md)).
- **owned-by:** [ProjectState](ProjectState.md) (`tasks: dict[str, Task]`).
- **joins:** [TaskResult](TaskResult.md), where `task.id == result.task_id`.
- **looks-like-but-is-not:** the agent-layer task objects in `orchestrator/agents/`, which return `AgentTaskResult`.

## If you change this

- **Hits:**
  - Three separate builders. `orchestrator/application/decomposer_service.py`, `decompose_project` tries `orchestrator/structured_outputs.py`, `TaskInput.to_task` first, and falls back to `orchestrator/application/decomposer.py`, `Decomposer._parse_decomposition` or `Decomposer._repair_partial_tasks`. A field the LLM should fill must be added to all three. `TaskInput` has no `target_path`, `module_name`, `tech_context` or `max_iterations`, so tasks from the first path never carry them.
  - `orchestrator/infrastructure/state.py`, `_task_to_dict` and `_task_from_dict`.
  - `orchestrator/engine_core/pipeline_executor.py`, `PipelineExecutor.execute`, and `orchestrator/engine_core/stages/generate.py`, `GenerateStage`, which read the fields.
- **Does not hit:**
  - `orchestrator/domain/task_factory.py`, `TaskFactory`: no caller found, so changing its thresholds or token limits changes no run.
  - `orchestrator/infrastructure/state_migration.py`: it has its own `_task_to_dict` and `_task_from_dict`, but no module imports it. Editing that pair does not change what is saved.
- **What a dependent task sees:** `orchestrator/domain/upstream_context.py`, `with_upstream_context` adds the outputs of its direct dependencies to `context` of a copy, at most 40,000 characters in all. Every task runs as a copy, so the retry notes and the model that a retry switches to are not saved.
- **`max_iterations` does not limit live retries.** The limit is `orchestrator/engine_core/stages/self_consistency.py`, `MAX_TASK_ATTEMPTS`. Its value is 2, which allows two retries, so three attempts, despite its name. `orchestrator/engine.py`, `Orchestrator` also passes it to `ProjectRunner`, where `orchestrator/application/unattended_guard.py`, `UnattendedGuard` checks it as the retry cap. Only the unused `CritiqueCycle` loops on `max_iterations`.
- **`hard_validators` veto.** `orchestrator/engine_core/stages/validate.py`, `ValidateStage` caps the score of a failing output at `FAIL_SCORE_FLOOR`, so the task is retried. `orchestrator/quality/validators.py`, `filter_validators_for_task` first drops the Python validators when the task does not look like Python. In a decomposed project only the validators in `orchestrator/domain/task_factory.py`, `OFFERED_VALIDATORS` are offered and accepted. The API server accepts any name.
- **Default mismatch:** the restore default for `max_output_tokens` is 4096, not 1500. It only matters for old saves that lack the key.

## Surfaces

| Surface | Role |
|---|---|
| `TaskInput.to_task`, `Decomposer` | writes (builds tasks) |
| `orchestrator/application/project_runner.py`, `ProjectRunner.run_project` | writes `target_language` on code tasks that lack it |
| `EnhancedSelfConsistencyStage` | writes `preferred_model` when a retry changes model |
| `orchestrator/infrastructure/state.py` | reads and writes |
| `PipelineExecutor`, stages | reads |
