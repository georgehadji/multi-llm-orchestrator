"""
Agent Model Registry: which kind of task each agent role does.

The models come from config/routing.json through ROUTING_TABLE. This file names none.

Usage:
    from orchestrator.agent_model_registry import AGENT_MODELS, get_model_for

    model = get_model_for(AgentRole.DEVELOPER)
    prefs = AGENT_MODELS[AgentRole.DEVELOPER].to_model_preferences()
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .agents.base import AgentRole
from .models import ROUTING_TABLE, Model, TaskType


@dataclass(frozen=True)
class AgentModelEntry:
    """The kind of task an agent role does, and the models routed to that task."""

    role: AgentRole
    task_type: TaskType

    @property
    def premium(self) -> Model:
        """The task's lead model."""
        lead: Model = ROUTING_TABLE[self.task_type][0]
        return lead

    @property
    def budget(self) -> Model:
        """Same as premium: routing.json has one list per task, not one per tier."""
        return self.premium

    def to_model_preferences(self) -> dict[TaskType, Model]:
        """Build the dict consumed by AgentBase.__init__(model_preferences=...).

        Returns a single-entry dict mapping this agent's task_type to its
        budget model. Callers can override the budget tier by passing a
        different dict.
        """
        return {self.task_type: self.budget}

    def premium_preferences(self) -> dict[TaskType, Model]:
        """Same as to_model_preferences() but using the premium tier."""
        return {self.task_type: self.premium}


# ═══════════════════════════════════════════════════════════════════════════════
# Centralised Registry — single place for all agent→model assignments
# ═══════════════════════════════════════════════════════════════════════════════

AGENT_MODELS: dict[AgentRole, AgentModelEntry] = {
    role: AgentModelEntry(role, task_type)
    for role, task_type in {
        AgentRole.ARCHITECT: TaskType.REASONING,
        AgentRole.DEVELOPER: TaskType.CODE_GEN,
        AgentRole.TESTER: TaskType.CODE_GEN,
        AgentRole.REVIEWER: TaskType.CODE_REVIEW,
        AgentRole.DEVOPS: TaskType.CODE_GEN,
        AgentRole.RESEARCHER: TaskType.DATA_EXTRACT,
        AgentRole.PRODUCT_MANAGER: TaskType.REASONING,
        AgentRole.QA: TaskType.CODE_REVIEW,
        AgentRole.USER: TaskType.WRITING,
    }.items()
}


# ═══════════════════════════════════════════════════════════════════════════════
# Public API
# ═══════════════════════════════════════════════════════════════════════════════


def get_model_for(role: AgentRole, tier: str = "budget") -> Model:
    """Look up a model for an agent role and tier.

    Args:
        role: The AgentRole to look up.
        tier: "budget" (default) or "premium".

    Returns:
        Model enum value.

    Raises:
        KeyError: If the role is not in AGENT_MODELS.
        ValueError: If tier is not "budget" or "premium".
    """
    entry = AGENT_MODELS[role]
    if tier == "premium":
        return entry.premium
    if tier == "budget":
        return entry.budget
    raise ValueError(f"Unknown tier '{tier}'. Use 'budget' or 'premium'.")


def build_all_model_preferences(tier: str = "budget") -> dict[AgentRole, dict[TaskType, Model]]:
    """Build model_preferences dicts for all agent roles.

    Args:
        tier: "budget" (default) or "premium".

    Returns:
        Dict mapping AgentRole → {TaskType → Model}, suitable for passing
        to AgentBase.__init__(model_preferences=...).
    """
    result: dict[AgentRole, dict[TaskType, Model]] = {}
    for role, entry in AGENT_MODELS.items():
        if tier == "premium":
            result[role] = entry.premium_preferences()
        else:
            result[role] = entry.to_model_preferences()
    return result


def get_default_model_preferences(
    role: AgentRole,
    tier: str = "budget",
    allows: Callable[[Model], bool] | None = None,
) -> dict[TaskType, Model]:
    """Get the default model_preferences for a single agent.

    Args:
        role: The AgentRole.
        tier: "budget" (default) or "premium". Both give the routed lead.
        allows: Says whether a model may be called. The first routed model that
            passes is used, or the lead when none does.

    Returns:
        Dict {TaskType → Model} for AgentBase.__init__(model_preferences=...).
    """
    task_type = AGENT_MODELS[role].task_type
    lead = get_model_for(role, tier)
    if allows is None:
        return {task_type: lead}
    return {task_type: next((m for m in ROUTING_TABLE[task_type] if allows(m)), lead)}


__all__ = [
    "AGENT_MODELS",
    "AgentModelEntry",
    "get_model_for",
    "build_all_model_preferences",
    "get_default_model_preferences",
]
