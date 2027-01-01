---
type: object
cluster: work
universe: ghost
status: verified
verified: 2026-12-27 at f56eaecb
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

`Orchestrator.run_job` takes it. Its `budget`, `job_id` and `team` take effect (see [charge-run-budget](../../processes/charge-run-budget.md)). `orchestrator/application/run_context.py`, `RunContext.job_scope` copies `policy_set`, `quality_mode` and `max_parallel_tasks` to the run context. `policy_set` takes effect: `orchestrator/application/policy_guard.py`, `PolicyGuard` applies it when a model is selected and again in `orchestrator/infrastructure/llm_client.py`, `UnifiedClient.call`, and it ends with the job. `max_parallel_tasks` takes effect too: `Orchestrator._execute_all` passes it to `PipelineRunner.execute_all`, and it ends with the job. `None`, the default, keeps the engine's own limit. No reader of `quality_mode` was found. `quality_targets` and `preferred_regions` have no reader outside the file loader. Setting any of those three changes nothing in a run.

## If you change this

- **Hits:** nothing found. Search the whole repository again before deleting, because a dynamic import would not show up.
- **Does not hit:** `Orchestrator.run_job`, which takes the class from `orchestrator/policy.py`.

## Surfaces

| Surface | Role |
|---|---|
| none | none |
