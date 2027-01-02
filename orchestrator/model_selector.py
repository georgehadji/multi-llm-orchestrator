"""
orchestrator/model_selector.py
───────────────────────────────
Health-aware model selection and tiered routing service.

Refactored to use Domain Services (RoutingService, CostService)
instead of hardcoded tables in models.py.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable

from .domain.model_registry import ModelRegistry
from .models import Model, TaskType, get_provider

if TYPE_CHECKING:
    from .domain.services.config_services import RoutingService, CostService

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants extracted for routing logic
# ---------------------------------------------------------------------------
_MODEL_TIERS: dict[Model, int] = {
    Model.DEEPSEEK_V4_FLASH: 0,
    Model.DEEPSEEK_V4_PRO: 0,
    Model.QWEN_3_7_MAX: 0,
    Model.QWEN_3_7_FLASH: 0,
    Model.QWEN_3_6_FLASH: 0,
    Model.XAI_GROK_4_5: 0,
    Model.CLAUDE_SONNET_5: 0,
    Model.CLAUDE_OPUS_4_8: 0,
    Model.GPT_4O: 0,
    Model.GPT_5_4: 0,
    Model.GPT_5_4_CODEX: 0,
    Model.GPT_4O_MINI: 0,
    Model.GEMINI_FLASH: 0,  # DEPRECATED — use GEMINI_3_6_FLASH
    Model.GEMINI_FLASH_LITE: 0,  # DEPRECATED — use GEMINI_3_5_FLASH_LITE
    Model.MOONSHOT_KIMI_K2_6: 0,
    Model.XIAOMI_MIMO_V2_FLASH: 0,
    Model.MINIMAX_M2_7: 0,
    Model.ZHIPU_GLM_5_2: 0,
    Model.ZHIPU_GLM_5_TURBO: 0,
    Model.ZHIPU_GLM_5_2: 0,
    Model.STEPFUN_STEP_3_5_FLASH: 0,
    Model.LLAMA_4_MAVERICK: 0,
    Model.PHI_4: 0,
    Model.CLAUDE_HAIKU_4_5: 0,
    Model.INKLING: 0,  # text, coding/agentic
    Model.LONGCAT_2_0: 0,  # text, budget coding MoE
    Model.KIMI_K3: 0,  # text, premium reasoning
    Model.MUSE_SPARK_1_1: 0,  # text, multi-agent
    # Image generation models
    Model.NANO_BANANA_2: 1,
    Model.KREA_2_LARGE: 1,
    Model.KREA_2_MEDIUM: 1,
    Model.KREA_2_MEDIUM_TURBO: 1,
    Model.GEMINI_3_6_FLASH: 0,
    Model.GEMINI_3_5_FLASH_LITE: 0,
    Model.LAGUNA_S_2_1: 0,
}

_COMPLEXITY_KEYWORDS = [
    "microservice",
    "distributed",
    "kubernetes",
    "cluster",
    "scalable",
    "authentication",
    "authorization",
    "OAuth",
    "JWT",
    "RBAC",
    "permissions",
    "database",
    "migration",
    "replication",
    "sharding",
    "caching",
    "redis",
    "real-time",
    "websocket",
    "streaming",
    "queue",
    "kafka",
    "rabbitmq",
    "multi-tenant",
    "SaaS",
    "API gateway",
    "load balancer",
    "CDN",
    "machine learning",
    "ML",
    "AI",
    "neural",
    "embedding",
    "vector",
]

_TECH_STACK_KEYWORDS = [
    "react",
    "next.js",
    "vue",
    "angular",
    "fastapi",
    "django",
    "flask",
    "express",
    "postgresql",
    "mongodb",
    "mysql",
    "docker",
    "terraform",
    "aws",
    "azure",
    "gcp",
]

_RELIABLE_DECOMPOSITION_MODELS: list[Model] = [
    Model.GPT_4O_MINI,
    Model.GPT_4O,
    Model.CLAUDE_SONNET_5,
    Model.DEEPSEEK_V4_FLASH,
    Model.QWEN_3_7_MAX,
    Model.QWEN_3_7_FLASH,
    Model.MOONSHOT_KIMI_K2_7_CODE,
    Model.GEMINI_3_6_FLASH,  # replaces deprecated GEMINI_FLASH
    Model.INKLING,
    Model.LONGCAT_2_0,
    Model.KIMI_K3,
    Model.LAGUNA_S_2_1,  # coding agent $0.10/$0.20
    Model.GEMINI_3_6_FLASH,  # coding/agentic
]

_MEDIA_TASKS = (TaskType.IMAGE_GEN, TaskType.VIDEO_GEN)


class ModelSelector:
    """
    Health-aware model selection service.
    """

    def __init__(
        self,
        api_health: dict[Model, bool],
        routing_service: RoutingService,
        cost_service: CostService,
        allows_fn: Callable[[Model], bool] | None = None,
    ) -> None:
        # The engine rebinds this to ModelHealthTracker.is_healthy, which owns the state.
        self.is_healthy: Callable[[Model], bool] = lambda m: api_health.get(m, True)
        self._routing = routing_service
        self._costs = cost_service
        self._allows_fn = allows_fn

    def allows(self, model: Model) -> bool:
        """True when the active policies permit *model*."""
        return self._allows_fn is None or self._allows_fn(model)

    def available_models(self, task_type: TaskType) -> list[Model]:
        """Get priority-ordered list of healthy, policy-compliant models for a task."""
        return [m for m in self._permitted(task_type) if self.is_healthy(m)]

    def _permitted(self, task_type: TaskType) -> list[Model]:
        """The task's permitted models, or permitted general ones when it has none."""
        permitted = [m for m in self._routing.get_models_for_task(task_type) if self.allows(m)]
        if permitted or task_type in _MEDIA_TASKS:
            return permitted
        # With a single vendor's key, some task types have no model of that vendor.
        return [m for m in dict.fromkeys(_RELIABLE_DECOMPOSITION_MODELS) if self.allows(m)]

    def decomposition_model(self, project_description: str) -> Model:
        """Select best model for project decomposition."""
        if project_description:
            logger.debug(
                "decomposition_model() does not use project_description — "
                "_COMPLEXITY_KEYWORDS/_TECH_STACK_KEYWORDS are declared but not "
                "wired into this selection"
            )

        # Structured decomposition calls OpenRouter directly, not through UnifiedClient,
        # so nothing would swap a retired model for its replacement.
        def usable(m: Model) -> bool:
            return self.allows(m) and not ModelRegistry.get_replacement_model(m.value)

        for m in _RELIABLE_DECOMPOSITION_MODELS:
            if usable(m) and self.is_healthy(m):
                return m

        # Fallback: any healthy model, or a tripped one when no other is permitted
        candidates = [m for m in Model if usable(m)]
        candidates = [m for m in candidates if self.is_healthy(m)] or candidates
        if not candidates:
            return Model.GPT_4O_MINI  # Ultimate fallback
        return min(candidates, key=lambda m: self._costs.get_cost(m)["output"])

    def select(self, task_type: TaskType) -> "Model | None":
        """Select the top-priority healthy model for a task type."""
        models = self.available_models(task_type)
        if not models:
            # A tripped model never recovers on its own within a run, so with every
            # model down the top permitted one is still worth trying.
            models = self._permitted(task_type)
        return models[0] if models else None

    def reviewer(self, generator: Model, task_type: TaskType) -> Model | None:
        """Select a diverse reviewer model."""
        gen_provider = get_provider(generator)
        candidates = self.available_models(task_type)

        # 1. Cross-provider
        for c in candidates:
            if get_provider(c) != gen_provider:
                return c

        # 2. Same provider, different model
        for c in candidates:
            if c != generator:
                return c

        return None

    def next_tier(self, current_model: Model, task_type: TaskType) -> Model | None:
        """Escalate to higher tier."""
        current_tier = _MODEL_TIERS.get(current_model, 0)
        candidates = [
            m for m in self.available_models(task_type) if _MODEL_TIERS.get(m, 0) > current_tier
        ]

        if not candidates:
            return None

        return min(candidates, key=lambda m: self._costs.get_cost(m)["output"])


class TieredModelRouter:
    """Tier-aware model routing with escalation tracking."""

    def __init__(
        self,
        api_health: dict[Model, bool],
        routing_service: RoutingService,
        cost_service: CostService,
        adaptive_router: Any | None = None,
    ) -> None:
        self._health = api_health
        self._routing = routing_service
        self._costs = cost_service
        self._adaptive = adaptive_router
        self._escalation_count: dict[str, int] = {}

    def available_models(self, task_type: TaskType) -> list[Model]:
        """Get available models, filtered by health and adaptive routing."""
        candidates = self._routing.get_models_for_task(task_type)
        available = [m for m in candidates if self._health.get(m, True)]

        if self._adaptive and hasattr(self._adaptive, "is_available"):
            available = [m for m in available if self._adaptive.is_available(m)]

        return available

    def escalate_tier(self, task_type: TaskType) -> None:
        """Track escalation level for a task type."""
        tier_key = f"{task_type.value}"
        self._escalation_count[tier_key] = self._escalation_count.get(tier_key, 0) + 1
        logger.info(
            f"Tier escalation for {task_type.value}: level {self._escalation_count[tier_key]}"
        )

    def fast_decomposition_model(self) -> Model:
        """Get a reliable model for decomposition."""
        # Reuse ModelSelector logic for consistency
        selector = ModelSelector(self._health, self._routing, self._costs)
        return selector.decomposition_model("")
