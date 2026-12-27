# Map — how to walk it

**Job:** let an agent answer "what is X" and "what else moves if I change X" before it reads source.

## Inputs
The code under `orchestrator/`. Verify a claim against source, not against another doc. If a comment or doc and the code disagree, the code wins and the card says so.

## Universes
| Universe | Meaning | Rule |
|---|---|---|
| live | In force | Implement and cite against these |
| leftover | Still present, not the main path | Touch only if that path is in scope |
| ghost | Named or filed, not wired | Do not implement against these |

Each card and [objects/_index.md](objects/_index.md) give the universe.

## Is this card out of date?
Take the commit from the card's `verified:` line and the files it cites, then run from the repo root:

`git diff --stat f22cd993 -- orchestrator/models.py orchestrator/infrastructure/state.py`

No output means the cited files have not changed since that commit, and that there are no uncommitted edits to them. Any output means: recheck the claims about those files before you rely on the card. Some cards were checked against uncommitted edits and say so; for those files, output is expected until the edits are committed.

## Name collisions
| Name | One | Other |
|---|---|---|
| `AuthenticationError` | `orchestrator/domain/exceptions.py` | `orchestrator/infrastructure/llm_client.py` |
| `COST_TABLE` | `orchestrator/models.py` (charged) | `orchestrator/domain/model_registry.py` (not charged) |
| `FALLBACK_CHAIN` | `orchestrator/models.py` (from JSON) | `orchestrator/cost_optimization/streaming_validator.py` (a fixed list) |
| `JobSpec` | `orchestrator/policy.py` (live) | `orchestrator/models.py` (ghost) |
| `ProjectSpec` | `orchestrator/application/conversation_agent.py` (chat input) | `orchestrator/models.py` (store assets) |
| `RunContext` | `orchestrator/application/run_context.py` (state of a run) | `orchestrator/application/unattended_guard.py` (input to the guard) |
| `TaskStatus`, `TaskResult` | `orchestrator/models.py` | `orchestrator/engine_core/a2a_protocol.py` |
| `Verdict` | `orchestrator/models.py` (ghost) | `orchestrator/generators/wf100/report.py` |
| `_task_to_dict`, `_task_from_dict` | `orchestrator/infrastructure/state.py` (live) | `orchestrator/infrastructure/state_migration.py` (not imported) |

Similar names for different things: `Budget` (one run) and `BudgetHierarchy` (across runs); `TokenBudget` and `TokenBudgetManager`; `orchestrator/domain/ports.py` and `orchestrator/ports.py`; `ConstraintPlanner` (picks models, tests only) and `ProjectPlanner` (orders tasks, live).

## Facts that cross several cards
- `TaskExecutor`, `CritiqueCycle` and `FallbackHandler` in `orchestrator/application/`, and `BudgetEnforcer` as an instance, are never constructed in `orchestrator/`. Code that only they reach does not run. The live path is `orchestrator/engine_core/pipeline_executor.py`, `PipelineExecutor` and the stages in `orchestrator/engine_core/stages/`.
- Older docs disagree with the code. `docs/DEV_GUIDE.md` places `Budget` in the models file, and `docs/CI_AND_CONTRACTS.md` gives the engine about 5,100 lines; it has about 1,400.

## Output
Cards under `objects/<cluster>/`, processes under `processes/`, and one table by kind of change in `effects/`. Status values are in [_meta/schema.md](_meta/schema.md).

## Human check
Open a few citations of a card before you mark it verified. A change to a card's claims needs a check of the matching row in `effects/CONTEXT.md`.
