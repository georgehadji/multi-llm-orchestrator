---
type: object
cluster: work
universe: live
status: verified
verified: 2026-12-27 at f56eaecb
entity: orchestrator/models.py
---

# TaskResult

What one task produced: output text, score, which model ran it, cost, status and attempt history.

## Why this shape

One record per task so a run can be saved and resumed. `success` is derived, not stored.

## Shape

- Core: `task_id`, `output`, `score`, `model_used: Model`, `reviewer_model`, `tokens_used`, `iterations`, `cost_usd`, `status=COMPLETED`, `critique`.
- Quality: `deterministic_check_passed`, `degraded_fallback_count`, `attempt_history`, `preflight_result`, `preflight_passed`.
- TDD artifacts: `test_files`, `tests_passed`, `tests_total`; plus `metadata` and `task_type`.
- `success` is true only when status is `COMPLETED` and `score > 0.5`. The docstring says "score > 0"; the code wins.
- `attempt_history` is a list of [AttemptRecord](AttemptRecord.md), one for each attempt that was retried.

Citations: `orchestrator/models.py`, `TaskResult`

## Connected to

- **owns:** a list of [AttemptRecord](AttemptRecord.md).
- **owned-by:** [ProjectState](ProjectState.md) (`results: dict[str, TaskResult]`).
- **joins:** [Task](Task.md) by id.
- **looks-like-but-is-not:** `orchestrator/engine_core/a2a_protocol.py`, `TaskResult`, and `AgentTaskResult` in `orchestrator/agents/`. Importing the wrong `TaskResult` gives a different type with no error at import.

## If you change this

- **Hits:**
  - `orchestrator/engine_core/pipeline.py`, `PipelineContext.to_task_result`, which builds the result and names each field.
  - `orchestrator/engine_core/pipeline_executor.py`, `PipelineExecutor.execute`, which adds `metadata["stop_reason"]` and, after retries, restores the best attempt. Only the fields in `_ATTEMPT_FIELDS` (`orchestrator/engine_core/pipeline.py`) are restored; any other per-attempt field keeps the last attempt's value.
  - `orchestrator/engine_core/pipeline_runner.py`, `_build_failure_result`, which builds the result of a task that raised.
  - `orchestrator/infrastructure/state.py`, `_result_to_dict` and `_result_from_dict`.
  - `orchestrator/output_writer.py`, `_write_summary_json`, which lists the fields by hand. A new field stays out of the summary until it is added there.
- **Does not hit:** `Task`. Also not `orchestrator/application/task_executor.py`, `TaskExecutor`: it builds this type, but nothing in `orchestrator/` constructs that class.
- **Silent loss today:** `_result_to_dict` does not write `preflight_result`, `preflight_passed`, `test_files`, `tests_passed` or `tests_total`, and of `metadata` it keeps only `stop_reason`. After resume the rest fall back to the defaults.
- Test: `tests/unit/test_pipeline_executor.py`, `test_stop_reason_survives_save_and_load`.

## Surfaces

| Surface | Role |
|---|---|
| `PipelineContext`, `PipelineExecutor`, `_build_failure_result` | writes |
| `orchestrator/infrastructure/state.py` | reads and writes |
| `orchestrator/output_writer.py` | reads |
