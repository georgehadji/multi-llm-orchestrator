---
type: object
cluster: work
universe: ghost
status: verified
verified: 2026-12-26 at f22cd993
entity: orchestrator/models.py
---

# JobSpec (models.py version)

An App Builder job spec: description, criteria, app type, docker flag, output dir. Nothing imports it.

## Why this shape

The docstring says it is separate from the policy-oriented `JobSpec` in `orchestrator/policy.py`. `__post_init__` rejects empty or oversized strings.

## Shape

- `description`, `success_criteria`, `app_type=""`, `docker=False`, `output_dir=""`.

Citations: `orchestrator/models.py`, `JobSpec`

## Why ghost

A search for imports of `JobSpec` in `orchestrator/` finds only the other class: `orchestrator/engine.py`, `orchestrator/agents/pool.py` and `orchestrator/project_mgmt/file.py` all import it from `orchestrator/policy.py`. `orchestrator/specs.py` defines `JobSpecV2`. Do not build on the `models.py` one.

## Connected to

- **owns / owned-by / joins:** none found.
- **looks-like-but-is-not:** `orchestrator/policy.py`, `JobSpec` (live), and `orchestrator/specs.py`, `JobSpecV2`.

## The live JobSpec, in case that is the one you want

`Orchestrator.run_job` takes it. Its `budget`, `job_id` and `team` take effect (see [charge-run-budget](../../processes/charge-run-budget.md)). Its `policy_set`, `quality_mode` and `max_parallel_tasks` are only copied to the run context by `orchestrator/engine.py`, `Orchestrator.run_job`, and no reader of those three context fields was found. `quality_targets` and `preferred_regions` have no reader outside the file loader. Setting any of the five changes nothing in a run.

## If you change this

- **Hits:** nothing found. Search the whole repository again before deleting, because a dynamic import would not show up.
- **Does not hit:** `Orchestrator.run_job`, which takes the class from `orchestrator/policy.py`.

## Surfaces

| Surface | Role |
|---|---|
| none | none |

## See

- Checked against the working tree, which had uncommitted edits to `orchestrator/engine.py`.
