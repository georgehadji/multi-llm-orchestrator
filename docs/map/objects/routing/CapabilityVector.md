---
type: object
cluster: routing
universe: ghost
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/domain/capability_vector.py
---

# CapabilityVector

A frozen record of a model's capability dimensions: context size, vision, tool use, JSON mode, price, plus four derived scores.

## Why this shape

Phase 0 of the ACR work: the type exists so `ModelProfile` can carry an optional field. The module says hydration and scoring are out of scope. It uses stdlib only, to satisfy the domain-purity contract.

## Shape

- Static: `max_context`, `vision`, `tool_use`, `json_mode`, `price`.
- Derived, default `None`: `reasoning`, `legal`, `coding`, `citation`.

Citations: `orchestrator/domain/capability_vector.py`, `CapabilityVector`

## Why ghost

The only field that uses it is `ModelProfile.capability`, commented "Phase 0: inert, unused by any backend". A search across `orchestrator/` and `tests/` found no code that sets or reads it besides its own unit test. Do not build routing logic on it.

## Connected to

- **owned-by:** `orchestrator/policy.py`, `ModelProfile`, as an optional field. The planner reads profiles: see [ConstraintPlanner](ConstraintPlanner.md).
- **looks-like-but-is-not:** `orchestrator/state_mgmt/capability_logger.py`, which logs events and does not use this type.

## If you change this

- **Hits:** `ModelProfile` and `tests/unit/test_capability_vector.py`.
- **Does not hit:** model selection. No backend reads it.

## Surfaces

| Surface | Role |
|---|---|
| tests | reads |
