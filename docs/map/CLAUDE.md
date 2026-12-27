# Map — catalog

System map of `orchestrator/`: the nouns, and what else moves when one changes. The source tree stays the source of truth. Cards cite it; they never replace it.

## Where do I go for...
| Question | Go to |
|---|---|
| What else moves if I change X | [effects/CONTEXT.md](effects/CONTEXT.md) |
| What is X? | [objects/_index.md](objects/_index.md), then the card |
| How is a run's budget charged | [processes/charge-run-budget.md](processes/charge-run-budget.md) |
| How is a run saved and resumed | [processes/save-and-resume-run.md](processes/save-and-resume-run.md) |
| What live, leftover and ghost mean, which names collide, is a card out of date | [CONTEXT.md](CONTEXT.md) |
| What node types exist, how are they named and cited | [_meta/schema.md](_meta/schema.md) |
| Add a card | copy from `_templates/` |

The clusters `work`, `money` and `routing` have cards. `ports` and `pipeline` are only listed in the index.

## Product name vs code name
| Product word | Code |
|---|---|
| Per-run budget | `orchestrator/budget.py`, `Budget` |
| Cross-run budget | `orchestrator/cost.py`, `BudgetHierarchy` |
| State store | `orchestrator/infrastructure/state.py`, `StateManager` (`orchestrator/state.py` is a shim) |
| LLM client | `orchestrator/infrastructure/llm_client.py`, `UnifiedClient` (`orchestrator/api_clients.py` is a shim) |

Entry files: edit this `CLAUDE.md` only. `AGENTS.md` and `routing.md` here are byte-identical copies. Regenerate with `cp CLAUDE.md AGENTS.md && cp CLAUDE.md routing.md`.
