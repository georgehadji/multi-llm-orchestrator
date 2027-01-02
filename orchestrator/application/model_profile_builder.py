"""
ModelProfile Builder — factory for default ModelProfile instances.
====================================================================

Moved from orchestrator/models.py to break a circular import:
policy.py → models.py, models.py → policy.py.

Rule 2: models.py = pure data. This factory belongs in the application
layer where it can freely import from both models.py and policy.py.
"""

from __future__ import annotations

from ..domain.model_registry import resolve_retired
from ..domain.decision_model import DECISION_MODEL
from ..domain.no_train_models import NO_TRAIN_MODEL_IDS
from ..models import COST_TABLE, Model, ROUTING_TABLE, TaskType, get_provider
from ..policy import ModelProfile


def decision_model_profile() -> ModelProfile:
    """What policies need to know about the decision model, which tasks are never routed to."""
    return ModelProfile(
        model=DECISION_MODEL,  # type: ignore[arg-type]  # judged by its ``value`` only
        provider=DECISION_MODEL.provider,
        cost_per_1m_input=DECISION_MODEL.usd_per_1m_input,
        cost_per_1m_output=0.0,
        compliance_tags=["no_train"],  # every call asks for the endpoint that keeps nothing
    )


def build_default_profiles() -> dict[Model, ModelProfile]:
    """
    Build a ModelProfile for every Model enum value using the static
    COST_TABLE and ROUTING_TABLE as the source of truth.

    Called once at Orchestrator construction time. Telemetry fields
    (quality_score, trust_factor, avg_latency_ms, …) start at their
    defaults and are updated at runtime by TelemetryCollector.
    """
    # Build capability map: {TaskType → priority_rank} for each model
    capability_map: dict[Model, dict[TaskType, int]] = {m: {} for m in Model}

    for task_type, model_list in ROUTING_TABLE.items():
        for rank, model in enumerate(model_list):
            capability_map[model][task_type] = rank

    profiles: dict[Model, ModelProfile] = {}

    for model in Model:
        costs = COST_TABLE.get(model, {"input": 5.0, "output": 20.0})

        # A retired model is judged by the one that is called in its place.
        sent_id, _ = resolve_retired(model.value, model)

        profiles[model] = ModelProfile(
            model=model,
            provider=get_provider(model),
            cost_per_1m_input=costs["input"],
            cost_per_1m_output=costs["output"],
            capable_task_types=capability_map.get(model, {}),
            compliance_tags=["no_train"] if sent_id in NO_TRAIN_MODEL_IDS else [],
        )

    return profiles
