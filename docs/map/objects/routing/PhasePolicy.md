---
type: object
cluster: routing
universe: ghost
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/domain/phase_policy.py
---

# PhasePolicy (with Phase and ReasoningEffort)

A table of per-phase temperature, thinking and reasoning-effort settings, with lookup functions.

## Why this shape

The module says it replaces temperature literals and reasoning checks scattered across services, so a tuning change touches one table. Values are justified in `docs/REASONING_AND_TEMPERATURE.md`, which names this file as the source of truth.

## Shape

- `Phase` enum: decompose, generate, critique, revise, evaluate, extract, summarize, creative, sampling.
- `ReasoningEffort`: none, low, medium, high.
- `PhasePolicy` frozen: `temperature`, `use_thinking`, `reasoning_effort`, `prefer_reasoning`, `exclude_reasoning`.
- `_PHASE_POLICY` table; per-`TaskType` temperature overrides built by enum value.
- Helpers: `policy_for`, `temperature_for`, `use_thinking_for`, `reasoning_effort_for`, `prefer_reasoning_for`.

Citations: `orchestrator/domain/phase_policy.py`, `PhasePolicy`; `orchestrator/domain/phase_policy.py`, `_PHASE_POLICY`

## Why ghost

A search across `orchestrator/` and `tests/` for `phase_policy`, `temperature_for`, `use_thinking_for` and `reasoning_effort_for` found an importer only in `tests/unit/test_phase_policy.py`. No production module reads the table, so it describes intended policy, not behaviour. A dynamic import would not show.

## Connected to

- **owns:** the policy table.
- **owned-by:** none found in production.
- **joins:** imports `TaskType` (see [WorkEnums](../work/WorkEnums.md)).
- **looks-like-but-is-not:** the phase names of [Budget](../money/Budget.md) (`BUDGET_PARTITIONS`), which are a different set, and `PhaseType` in `orchestrator/phase_aware_models.py`, which the reasoning pipelines use.

## If you change this

- **Hits:** `tests/unit/test_phase_policy.py` and `docs/REASONING_AND_TEMPERATURE.md`. The module says to change both together.
- **Does not hit:** actual request temperature or reasoning settings today, since nothing calls it.
- **Enum coupling:** the per-task overrides look up `TaskType` by value, so renaming a `TaskType` value silently drops its override.

## Surfaces

| Surface | Role |
|---|---|
| tests | reads |
