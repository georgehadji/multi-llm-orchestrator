# effects/ — what else moves if I change X

**Job:** start from the change you want to make and find what it hits. Each row names the one thing most likely to be missed, then the cards that hold the rest.

Covers the `work`, `money` and `routing` clusters. It does not cover `ports` or `pipeline`: no card there is written, so for stages, port protocols, the LLM client and the state store beyond saving a run, read the source.

Checked 2026-12-27 at bde07cc1. The working tree had uncommitted edits to `orchestrator/engine.py`, `orchestrator/application/project_runner.py`, `orchestrator/engine_core/container.py` and `orchestrator/engine_core/stages/self_consistency.py`. The cards carry the path and symbol for each claim.

## Models and routing

| I want to... | Easiest thing to miss | Cards | Tests |
|---|---|---|---|
| Add a model | A price in `orchestrator/models.py`, `COST_TABLE`. Without one the estimate uses 5 and 20 dollars, but the real charge is 0, so the budget never sees the spend. | [Model](../objects/routing/Model.md) | `tests/test_models.py`, `tests/unit/test_vfm_routing.py` |
| Change a price | Edit `orchestrator/models.py`, `COST_TABLE`. `orchestrator/domain/model_registry.py`, `ModelRegistry` has a second table that no run charges from. | [Model](../objects/routing/Model.md), [ModelRegistry](../objects/routing/ModelRegistry.md) | `tests/unit/test_hunt_t11_core_architecture.py`, `tests/unit/test_cost_table_pricing_sync.py` |
| Change which model runs a task type | An id in `orchestrator/config/routing.json` that is not a `Model` member is dropped without a warning. Decomposition ignores this file and reads `orchestrator/model_selector.py`, `_RELIABLE_DECOMPOSITION_MODELS`. | [Model](../objects/routing/Model.md), [ConstraintPlanner](../objects/routing/ConstraintPlanner.md) | `tests/unit/test_hunt_routing_json_config_drift.py`, `tests/unit/test_vfm_routing.py` |
| Change the fallback of a model | A low-score retry reads `orchestrator/config/fallbacks.json` too, not only a failed call. The first model of each task type needs an entry that names a different model. | [Model](../objects/routing/Model.md) | `tests/test_bug_regression.py` |
| Retire a dead model | An entry in `ModelRegistry.UNAVAILABLE_MODELS` reroutes nothing. Change `orchestrator/config/routing.json`, `orchestrator/config/fallbacks.json` and `_RELIABLE_DECOMPOSITION_MODELS`. | [ModelRegistry](../objects/routing/ModelRegistry.md), [Model](../objects/routing/Model.md) | `tests/unit/test_openrouter_model_audit.py`, `tests/unit/test_openrouter_dead_id_remap.py` |
| Change how a model is scored or filtered (policy, region, rate limit) | `ConstraintPlanner` does not choose the model in a run. `orchestrator/model_selector.py`, `ModelSelector.select` does, and it checks health only. | [ConstraintPlanner](../objects/routing/ConstraintPlanner.md) | `tests/unit/test_planner.py` covers the planner only |
| Change temperature or reasoning effort | `orchestrator/domain/phase_policy.py` looks like the place, but nothing in a run reads it. | [PhasePolicy](../objects/routing/PhasePolicy.md) | `tests/unit/test_phase_policy.py` covers the table only |

## Tasks, results and resume

| I want to... | Easiest thing to miss | Cards | Tests |
|---|---|---|---|
| Add a task field that must survive resume | Both `orchestrator/infrastructure/state.py`, `_task_to_dict` and `_task_from_dict`. Do not edit the pair with the same names in `orchestrator/infrastructure/state_migration.py`; nothing imports that file. | [Task](../objects/work/Task.md), [save-and-resume-run](../processes/save-and-resume-run.md) | None found that round-trips every task field. Add one. |
| Add a task field the LLM fills in | There are three builders. `orchestrator/structured_outputs.py`, `TaskInput.to_task` runs first; the two in `orchestrator/application/decomposer.py`, `Decomposer` run only if it fails. | [Task](../objects/work/Task.md) | None found that compares the three |
| Add a task type | The type list written by hand in `orchestrator/structured_outputs.py`, `TaskInput`. Without it the first decomposition path rejects the new type. Also add a key to `orchestrator/config/routing.json`. | [WorkEnums](../objects/work/WorkEnums.md) | `tests/test_models.py`, `tests/test_phase8_mvos.py` cover the routing table and retry template, not `TaskInput` |
| Add a field to a task result | The field also has to exist on `PipelineContext`, and a stage has to fill it. `orchestrator/engine_core/pipeline.py`, `PipelineContext.to_task_result` must copy it, and `orchestrator/infrastructure/state.py`, `_result_to_dict` and `_result_from_dict` must name it; read it with `d.get`, or older saves cannot be loaded. If each attempt sets its own value, add it to `best` in `orchestrator/engine_core/pipeline_executor.py`, `PipelineExecutor.execute`, or the best output is stored with the last attempt's value. A new `metadata` key is dropped on save; only `stop_reason` is kept. | [TaskResult](../objects/work/TaskResult.md) | `tests/unit/test_pipeline_executor.py`, `tests/unit/test_pipeline_context.py`, `tests/test_pipeline.py` |
| Add a retry record field | `_attempt_to_dict` and `_attempt_from_dict` in `orchestrator/infrastructure/state.py` name every field; one missing there is lost on resume. `orchestrator/output_writer.py`, `_write_summary_json` also lists the fields by hand. | [AttemptRecord](../objects/work/AttemptRecord.md) | `tests/unit/test_audit_wave_e.py`, `tests/unit/test_pipeline_context.py` |
| Change the number of retries | `Task.max_iterations` is not read by the live pipeline. Change `orchestrator/engine_core/stages/self_consistency.py`, `MAX_TASK_ATTEMPTS`. | [Task](../objects/work/Task.md) | `tests/test_phase6_10_comprehensive.py` covers the stage |
| Change the pass score | The decomposition reply sets it per task. The default 0.85 is written in `orchestrator/structured_outputs.py`, `TaskInput` and twice in `orchestrator/application/decomposer.py`. `orchestrator/config/thresholds.json` and `orchestrator/domain/task_factory.py` are not read for it. | [Task](../objects/work/Task.md) | `tests/unit/test_audit_wave_e.py` |
| Add a run status | `RESUMABLE_STATUSES` in `orchestrator/models.py`. A status missing there makes the next run start from the beginning. | [WorkEnums](../objects/work/WorkEnums.md), [save-and-resume-run](../processes/save-and-resume-run.md) | `tests/unit/test_audit_wave_c.py`, `tests/unit/test_resume_time_accounting.py` |
| Add a field to the run state | Give it a default and read it with `d.get`. If an old save cannot be read, the run starts again with only a log line. Also name it in `orchestrator/engine_core/state_coordinator.py`, `StateCoordinator.make_state`. | [ProjectState](../objects/work/ProjectState.md) | `tests/integration/test_project_runner.py`, `tests/unit/test_audit_wave_c.py` |

## Money

| I want to... | Easiest thing to miss | Cards | Tests |
|---|---|---|---|
| Change the budget of a run in code | Never assign a new `Budget`. Stages keep the first one. Use `orchestrator/application/run_context.py`, `RunContext.apply_budget`. | [Budget](../objects/money/Budget.md), [charge-run-budget](../processes/charge-run-budget.md) | `tests/unit/test_audit_wave_a_review.py` |
| Change the cap of a project that will be resumed | The saved cap is ignored. The new run's `max_usd` applies, and the saved spend counts against it. | [Budget](../objects/money/Budget.md) | `tests/integration/test_resumption_service.py` covers the restored spend |
| Add or rename a budget phase | The name is also a key in the defaults of `phase_spent` and `phase_tokens`. `Budget.charge` skips an unknown phase without an error. Phase shares stop no spend. | [Budget](../objects/money/Budget.md) | `tests/test_budget.py` covers `phase_spent` for a known phase |
| Add a field to the budget | `Budget.reset_limits` must clear it, `_budget_to_dict` and `_budget_from_dict` must save it, and `orchestrator/application/resumption_service.py`, `ResumptionService._restore_budget` must copy it. | [Budget](../objects/money/Budget.md) | `tests/unit/test_audit_wave_a_review.py`, `tests/unit/test_resume_time_accounting.py` |
| Add a paid LLM call | Nothing charges it for you. Reserve before the call if tasks can run in parallel, then commit or release. | [charge-run-budget](../processes/charge-run-budget.md) | `tests/unit/test_audit_b6_b7.py`, `tests/unit/test_audit_wave_b.py` |
| Change org, team or job caps | They apply only through `Orchestrator.run_job` and only if the caller passes a `BudgetHierarchy`. `run_project` never checks them. | [BudgetHierarchy](../objects/money/BudgetHierarchy.md) | `tests/unit/test_audit_wave_b.py`, `tests/unit/test_hunt_p3_money.py`, `tests/unit/test_hunt_t1_money.py` |
