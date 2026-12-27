# Noun index

One line per noun. Universe is `live` unless stated. Entries under `work`, `routing` and `money` have a card with its own date and commit. Entries under `ports` and `pipeline` are stubs: names from an inventory, not checked against source.

## work
- [ProjectState](work/ProjectState.md) — the whole run, saved and resumed — `orchestrator/models.py`
- [Task](work/Task.md) — one unit of work — `orchestrator/models.py`
- [TaskResult](work/TaskResult.md) — what one task produced — `orchestrator/models.py`
- [AttemptRecord](work/AttemptRecord.md) — one low-scoring attempt — `orchestrator/models.py`
- [WorkEnums](work/WorkEnums.md) (`TaskType`, `TaskStatus`, `ProjectStatus`, `RESUMABLE_STATUSES`) — `orchestrator/models.py`
- [Verdict](work/Verdict.md) — ghost, no run builds a verifier — `orchestrator/models.py`
- [ProjectSpec](work/ProjectSpec.md) — leftover, App Store assets only — `orchestrator/models.py`
- [JobSpec](work/JobSpec.md) — ghost, no importer; the live one is in `orchestrator/policy.py` — `orchestrator/models.py`

## routing
- [Model](routing/Model.md) (with `ROUTING_TABLE`, `FALLBACK_CHAIN`, `COST_TABLE`) — `orchestrator/models.py`
- [ModelRegistry](routing/ModelRegistry.md) (with `ModelConfig`) — replaces retired ids in every run; the rest serves reasoning pipelines and audit scripts — `orchestrator/domain/model_registry.py`
- [ConstraintPlanner](routing/ConstraintPlanner.md) — leftover, selection only called from tests — `orchestrator/planner.py`
- [CapabilityVector](routing/CapabilityVector.md) — ghost, inert field — `orchestrator/domain/capability_vector.py`
- [PhasePolicy](routing/PhasePolicy.md) (with `Phase`, `ReasoningEffort`) — ghost, only tests import it — `orchestrator/domain/phase_policy.py`

## money
- [Budget](money/Budget.md) — spend and time of one run — `orchestrator/budget.py`
- [BudgetHierarchy](money/BudgetHierarchy.md) — caps across runs, only if the caller passes one — `orchestrator/cost.py`
- [CostPredictor](money/CostPredictor.md) — ghost, accepted and stored but never used — `orchestrator/cost.py`
- [CostForecaster](money/CostForecaster.md) (with `ForecastReport`, `RiskLevel`) — ghost, no call site found — `orchestrator/cost.py`
- [TokenBudgetManager](money/TokenBudgetManager.md) — ghost, no live caller — `orchestrator/infrastructure/token_budget.py`

## ports (stubs)
- Port protocols and `Null*` adapters — `orchestrator/domain/ports.py`
- `StateManager` — `orchestrator/infrastructure/state.py`
- `UnifiedClient`, `APIResponse` — `orchestrator/infrastructure/llm_client.py`

## pipeline (stubs)
- `TaskPipeline`, `PipelineContext`, `PipelineStage` — `orchestrator/engine_core/pipeline.py`
- Stages — `orchestrator/engine_core/stages/`
- `ProjectConstitution` — `orchestrator/domain/constitution.py`

## leftover files (not nouns, listed so nobody builds on them)
- `orchestrator/state.py`, `orchestrator/api_clients.py` — shims over `orchestrator/infrastructure/`
