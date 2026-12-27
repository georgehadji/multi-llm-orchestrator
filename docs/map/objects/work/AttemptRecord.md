---
type: object
cluster: work
universe: live
status: verified
verified: 2026-12-27 at bde07cc1
entity: orchestrator/models.py
---

# AttemptRecord

One attempt that scored below the threshold, kept as a record of why the task was retried.

## Why this shape

Plain strings, numbers and a list only (`model_used` is `Model.value`, `output_snippet` is the first 200 characters), so it serializes without conversion.

## Shape

- `attempt_num`, `model_used`, `output_snippet`, `failure_reason`, `validators_failed`, `score` (default 0.0).
- The comment on `attempt_num` says it is 1-based. The live writer stores `ctx.attempt`, which starts at 0. The code wins.

Citations: `orchestrator/models.py`, `AttemptRecord`

## Connected to

- **owns:** nothing.
- **owned-by:** [TaskResult](TaskResult.md) (`attempt_history`).
- **joins:** written on the live path only by `orchestrator/engine_core/stages/self_consistency.py`, `EnhancedSelfConsistencyStage.process`. `orchestrator/application/critique_cycle.py`, `CritiqueCycle` also builds it, but nothing in `orchestrator/` constructs that class.
- **looks-like-but-is-not:** `attempt_number` in `orchestrator/operations/resilience.py`, which counts call retries, not quality retries.

## If you change this

- **Hits:**
  - `orchestrator/engine_core/pipeline.py`, `PipelineContext.to_task_result`. It passes the records on unchanged.
  - `orchestrator/infrastructure/state.py`, `_attempt_to_dict` (two branches, one for records and one for raw dicts) and `_attempt_from_dict`.
  - `orchestrator/output_writer.py`, `_write_summary_json`, and `orchestrator/pattern_learner/extractor.py`, `PatternExtractor`. Both read attributes such as `a.attempt_num`, so they need records, not dicts. The writer names each field, so a new field stays out of the summary file until it is added there. It leaves out `score`.
  - Tests: `tests/unit/test_audit_wave_e.py`, `test_better_first_attempt_wins`; `tests/unit/test_pipeline_context.py`, `test_retried_task_is_written_to_summary_json`.
- **Does not hit:** `Verdict` (a pass or fail from a verifier). `orchestrator/prompt_builder.py`, `DeltaPrompt` reads the record too, but only `CritiqueCycle` calls it, so the live retry prompt does not use this record.

## Surfaces

| Surface | Role |
|---|---|
| `EnhancedSelfConsistencyStage` | writes |
| `PipelineContext.to_task_result` | passes on unchanged |
| `orchestrator/infrastructure/state.py` | reads and writes |
| `orchestrator/output_writer.py` | reads |

## See

- Process: [save-and-resume-run](../../processes/save-and-resume-run.md)
- Checked against the working tree, which had uncommitted edits to `orchestrator/engine_core/stages/self_consistency.py`.
