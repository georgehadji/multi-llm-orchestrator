# Schema — the rules of this map

Closed set of node types and labels. When practice and this file disagree, reconcile the same day.

## Node types
| `type:` | Lives at | Carries |
|---|---|---|
| object | `objects/<cluster>/<Name>.md` | One noun: why, shape, connections, Hits / Does not hit |
| process | `processes/<slug>.md` | One real movement: Input → Movement → Output, steps with citations |

No other types. `effects/CONTEXT.md` is not a card. It is a table by kind of change that points to the cards. Add a row only when the cards it needs are verified.

## Labels
`type`, `cluster` (work, routing, money, ports, pipeline), `universe` (live, leftover, ghost), `status` (stub, verified, stale), `verified` (date and commit), `entity` (owning file path). Processes have no cluster, universe or entity; they add `consumes:` and `produces:`.

`verified` means every citation on the card was opened at that commit. `stale` means a cited file has changed and the card was not rechecked, or a claim could not be confirmed; the card says which.

## Citations
- Full path from the repo root, then the symbol, each in backticks with a comma between: `orchestrator/budget.py`, `Budget.charge`.
- No line numbers. They go wrong with the next edit; a symbol can be searched for.
- After a card has given a file's full path once, the short name is fine on that card if it is unambiguous there.
- If a cited file has uncommitted edits, the card says so in one sentence.

## Naming
- Object cards: the code name, Title Case, e.g. `ProjectState.md`.
- Process cards: kebab-case, e.g. `save-and-resume-run.md`.
- `_index.md` is edited by hand until a generator exists. Rebuild it, do not patch it, once one does.
