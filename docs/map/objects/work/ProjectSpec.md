---
type: object
cluster: work
universe: leftover
status: verified
verified: 2026-12-27 at f56eaecb
entity: orchestrator/models.py
---

# ProjectSpec (models.py version)

Input for App Store asset generation: a name, a description and criteria. It is not the main project input.

## Why this shape

Three plain strings, documented as "Project specification for App Store asset generation".

## Shape

- `name`, `description=""`, `criteria=""`.

Citations: `orchestrator/models.py`, `ProjectSpec`

## Who uses it

Only `orchestrator/app_store_assets.py`, `AppStoreAssetGenerator` and `orchestrator/appbuilder/store_assets.py`, `AppStoreAssetGenerator`. No other module was found that calls either generator, so it is `leftover`.

## Connected to

- **owns / owned-by:** none.
- **looks-like-but-is-not:** `orchestrator/application/conversation_agent.py`, `ProjectSpec`. That one holds `project_description`, `success_criteria`, `core_features`, `platform` and more, and feeds the orchestrator from chat through `to_orchestrator_args`.

## If you change this

- **Hits:** the two store-asset generators.
- **Does not hit:** `ProjectState`, `run_project`, or the chat `ProjectSpec`.

## Surfaces

| Surface | Role |
|---|---|
| `orchestrator/app_store_assets.py`, `orchestrator/appbuilder/store_assets.py` | reads |
