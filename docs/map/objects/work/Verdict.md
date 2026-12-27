---
type: object
cluster: work
universe: ghost
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/models.py
---

# Verdict

An immutable pass or fail plus a 0..1 score returned by a verifier. The code that would use it exists, but no run builds a verifier.

## Why this shape

Frozen so a verdict cannot change after a cascade reads it. `signals` records which sub-checks fired, for telemetry.

## Shape

- `passed: bool`, `score: float`, `signals: tuple[str, ...] = ()`, `detail: str = ""`.

Citations: `orchestrator/models.py`, `Verdict`

## Why ghost

Outside docstrings, nothing in `orchestrator/` constructs `PythonASTVerifier`, `JSONSchemaVerifier`, `RegexAssertVerifier` or `CompositeVerifier`. The two consumers take an optional `verifier` that production leaves at `None`: `orchestrator/engine_core/stages/self_consistency.py`, `EnhancedSelfConsistencyStage.build_kwargs` does not pass one, and `orchestrator/cost_optimization/model_cascading.py`, `ModelCascader` is only constructed there by `cascading_generate`, without a verifier. Tests do pass verifiers.

## Connected to

- **owns:** nothing.
- **owned-by:** returned by `orchestrator/verification/port.py`, `Verifier.verify`.
- **joins:** built in `orchestrator/verification/composite.py`, `orchestrator/verification/json_schema.py`, `orchestrator/verification/python_ast.py` and `orchestrator/verification/regex_assert.py`.
- **looks-like-but-is-not:** `orchestrator/generators/wf100/report.py`, `Verdict` (an Enum), and `orchestrator/services/completion_judge.py`, `JudgeVerdict`.

## If you change this

- **Hits:** the four verifiers, the two consumers above, and their tests: `tests/contracts/test_verifier_port.py`, `tests/unit/test_verifiers.py`, `tests/unit/test_cascade_with_verifier.py`.
- **Does not hit:** the score or status of a live run, and persistence. The website audit uses the wf100 `Verdict`, not this one.

## Surfaces

| Surface | Role |
|---|---|
| `orchestrator/verification/` | writes |
| tests | constructs verifiers and reads the result |

## See

- Checked against the working tree, which had uncommitted edits to `orchestrator/engine_core/stages/self_consistency.py`.
