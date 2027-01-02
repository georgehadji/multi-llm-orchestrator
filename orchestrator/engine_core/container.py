"""
ServiceContainer — Factory for all Orchestrator collaborators
================================================================
Author: Georgios-Chrysovalantis Chatzivantsidis

Phase 5 of the Master Architecture Enhancement Plan.
Centralizes the wiring of 30+ collaborators that were previously
inline in Orchestrator.__init__.

Usage:
    container = ServiceContainer.build(budget=budget, cache=cache, ...)
    orch = Orchestrator(container=container)
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

if TYPE_CHECKING:
    from .architect import Architect
    from .decomposer import Decomposer
    from .pipeline import TaskPipeline
    from .pipeline_executor import PipelineExecutor
    from .pipeline_runner import PipelineRunner
    from .project_planner import ProjectPlanner
    from .stages import ConstitutionGate
    from .state_coordinator import StateCoordinator
    from .context_service import ContextService
    from ..application.executor import ExecutorService
    from ..application.evaluator import EvaluatorService
    from ..application.model_health_tracker import ModelHealthTracker
    from ..application.resumption_service import ResumptionService
    from ..application.skill_store import SkillStore
    from ..circuit_breaker import CircuitBreakerRegistry
    from ..cost import BudgetHierarchy
    from ..cost_predictor import CostPredictor
    from ..domain.services.config_services import (
        RoutingService,
        CostService,
        ConfigurationService,
    )
    from ..hitl.gate import HumanInTheLoop
    from ..infrastructure.telemetry_snapshotter import TelemetrySnapshotter
    from ..preflight import PreflightValidator
    from ..services import GeneratorService, ObservabilityService
    from ..telemetry_store import TelemetryStore
    from ..application.budget_enforcer import BudgetEnforcer
    from ..ara_execution_strategy import ARAExecutionStrategy

    try:
        from ..task_guard import TaskGuard
    except ImportError:
        from ..concurrency_controller import TaskConcurrencyGuard as TaskGuard

from ..api_clients import UnifiedClient
from ..budget import Budget
from ..domain.ports import (
    ProjectProbePort,
    CachePort,
    EventPort,
    HookRegistryPort,
    NullEventBus,
    NullHookRegistry,
    StatePort,
    ValidatorPort,
)

if TYPE_CHECKING:
    from ..cost_optimization import (
        AdaptiveTemperatureController,
        DependencyContextInjector,
        PromptCacher,
        SpeculativeGenerator,
        StreamingValidator,
        TokenBudget,
    )
    from ..model_registry import ModelCascader  # type: ignore[attr-defined]
else:
    try:
        from ..cost_optimization import (
            AdaptiveTemperatureController,
            DependencyContextInjector,
            PromptCacher,
            SpeculativeGenerator,
            StreamingValidator,
            TokenBudget,
        )
    except ImportError:
        AdaptiveTemperatureController = None
        DependencyContextInjector = None
        PromptCacher = None
        SpeculativeGenerator = None
        StreamingValidator = None
        TokenBudget = None

    try:
        from ..model_registry import ModelCascader
    except ImportError:
        ModelCascader = None
from ..model_selector import ModelSelector, TieredModelRouter
from ..policy_engine import PolicyEngine
from ..telemetry import TelemetryCollector
from ..tracing import Tracer

logger = logging.getLogger("orchestrator.container")


def _discover_stages() -> list[type] | None:
    """
    Discover pipeline stage classes via entry points, sorted by ``priority``.

    Returns ``None`` on any failure (no entry-point group, import error, …),
    signalling the caller to fall back to the hardcoded stage list.

    Each stage must declare a ``priority: int`` class attribute.  Lower values
    run first.  Entry points are registered in ``pyproject.toml`` under the
    ``orchestrator.pipeline.stages`` group.
    """
    try:
        from importlib.metadata import entry_points

        # Sequence[Any]: this holds EntryPoint objects from importlib.metadata
        # OR plain "module:Class" strings from the fallback list, and the loop
        # below dispatches on which it got.
        eps: "Sequence[Any]" = entry_points(group="orchestrator.pipeline.stages")
        if not eps:
            # Fall back to direct import when metadata isn't available
            # (e.g. package not reinstalled after entry-point change)
            eps = _FALLBACK_ENTRY_POINTS

        stage_classes: list[tuple[int, type]] = []
        for ep in eps:
            cls = ep.load() if hasattr(ep, "load") else _load_fallback(ep)
            prio = getattr(cls, "priority", 999)
            stage_classes.append((prio, cls))

        stage_classes.sort(key=lambda x: x[0])
        return [cls for _, cls in stage_classes]
    except Exception:
        logger.debug("Entry-point stage discovery failed — using hardcoded stages")
        return None


# Fallback entry points when pip install -e . hasn't been re-run after
# adding/modifying entry points in pyproject.toml.
# Only classes implementing the stage interface (`async def process(ctx)`) belong
# here — TaskPipeline awaits stage.process(ctx). TaskContextEnricher (a helper:
# build_prefix / enrich_with_visual_context) and MAPElitesPipeline (a BasePipeline:
# execute(task, context)) were listed here despite being neither, and broke every
# task once stage discovery started working. Guarded by
# tests/unit/test_container_stage_discovery.py.
_FALLBACK_ENTRY_POINTS: list[str] = [
    "orchestrator.engine_core.stages.constitution_gate:ConstitutionGate",
    "orchestrator.engine_core.stages.generate:GenerateStage",
    "orchestrator.engine_core.stages.critique:CritiqueStage",
    "orchestrator.engine_core.stages.design_critique:DesignCritiqueStage",
    "orchestrator.engine_core.stages.evaluate:EvaluateStage",
    "orchestrator.engine_core.stages.validate:ValidateStage",
    "orchestrator.engine_core.stages.persuasion_defense:PersuasionDefenseStage",
    "orchestrator.engine_core.stages.preflight:PreflightStage",
    "orchestrator.engine_core.stages.self_consistency:EnhancedSelfConsistencyStage",
]


def _load_fallback(path: str) -> type:
    """Import a class from a ``module.path:ClassName`` string."""
    module_path, class_name = path.split(":", 1)
    import importlib

    mod = importlib.import_module(module_path)
    return cast("type", getattr(mod, class_name))


def _wire_acr_backend(planner: Any, flags: Any) -> None:
    """
    ACR Phase 0 seam: swap ConstraintPlanner's backend per ORCH_ACR_BACKEND.

    off    (default) — no-op, planner keeps its GreedyBackend default.
    shadow            — ACR runs read-only alongside GreedyBackend; routing
                         is untouched, only a comparison log line is added.
    on                — ACR becomes the authoritative selection backend.
    """
    from ..operations.optimization import AdaptiveCapabilityBackend

    if flags.acr_backend == "on":
        planner.set_backend(AdaptiveCapabilityBackend(mode="on"))
    elif flags.acr_backend == "shadow":
        planner.set_shadow_backend(AdaptiveCapabilityBackend(mode="shadow"))
    # else: "off" -> no-op


def build_project_probe() -> ProjectProbePort:
    """Return what installs, starts and tests a generated project. It needs Docker."""
    from ..infrastructure.sandboxes import DockerProjectProbe

    return DockerProjectProbe()


@dataclass
class ServiceContainer:
    """Holds all wired collaborators for the Orchestrator.

    Every service/component that the Orchestrator needs to function
    is wired here via the factory method ``build()``.

    Lazy-init attributes (accessed via ``@property``) are not included
    here — they remain property-based for efficiency.
    """

    budget: Budget
    client: UnifiedClient
    cache: CachePort
    state_mgr: StatePort

    # Core services
    task_guard: Any  # TaskGuard (import guarded)
    results_lock: asyncio.Lock
    selector: ModelSelector  # also satisfies PlannerPort
    tiered_router: TieredModelRouter = None
    telemetry: TelemetryCollector = None
    tracer: Tracer = None
    policy_engine: PolicyEngine = None
    planner: Any = None  # ConstraintPlanner (circular-safe)
    project_planner: Optional[ProjectPlanner] = None
    pipeline_runner: Optional[PipelineRunner] = None
    preflight_validator: Optional[PreflightValidator] = None
    hook_registry: Optional[HookRegistryPort] = None
    validator: Optional[ValidatorPort] = None
    decomposer: Optional[Decomposer] = None
    architect: Optional[Architect] = None
    executor: Optional[ExecutorService] = None
    evaluator: Optional[EvaluatorService] = None
    generator: Optional[GeneratorService] = None
    policy_guard: Optional[Any] = None  # PolicyGuard — who may be called in this run
    verification_gate: Optional[Any] = None  # VerificationGate (WBS-1)
    verification_policy: Optional[Any] = None  # VerificationPolicy (WBS-1)
    refinement_service: Optional[Any] = None  # RefinementService (Phase 6)
    ara: Any = None
    ara_strategy: Optional[ARAExecutionStrategy] = None
    pipeline: Optional[TaskPipeline] = None
    pipeline_executor: Optional[PipelineExecutor] = (
        None  # PipelineExecutor (wired via wire_pipeline_executor)
    )
    project_probe: Any = None  # tries a finished project out in Docker
    constitution_gate: Optional[ConstitutionGate] = (
        None  # ConstitutionGate (optional, phase -1 stage)
    )
    dep_resolver: Any = None
    event_bus: Optional[EventPort] = None
    adaptive_router: Any = None
    telemetry_store: Optional[TelemetryStore] = None
    semantic_cache: Any = None
    cb_registry: Optional[CircuitBreakerRegistry] = None
    health_tracker: Optional[ModelHealthTracker] = None  # ModelHealthTracker
    budget_enforcer: Optional[BudgetEnforcer] = None  # BudgetEnforcer
    resumption_service: Optional[ResumptionService] = None  # ResumptionService
    skill_store: Optional[SkillStore] = None
    snapshotter: Optional[TelemetrySnapshotter] = None
    observability: Optional[ObservabilityService] = None
    context_compressor: Any = None
    memory_provider_mgr: Any = None
    pattern_store: Any = None
    pattern_extractor: Any = None
    pattern_injector: Any = None
    pattern_curator: Any = None
    batch_guard: Any = None
    batch_runner: Any = None
    tool_guardrails: Any = None
    optim_config: Any = None
    meta_v2: Any = None

    # New Domain Services (Phase 2 refactor)
    routing_service: Optional[RoutingService] = None
    cost_service: Optional[CostService] = None
    config_service: Optional[ConfigurationService] = None
    state_coordinator: Optional[StateCoordinator] = None
    context_service: Optional[ContextService] = None

    git_integration: Any = None
    output_dir: Path | None = None

    # Dashboard
    dashboard_integration: Any = None

    # Cost optimization
    cache_optimizer: Any = None
    cost_predictor: Optional[CostPredictor] = None
    budget_hierarchy: Optional[BudgetHierarchy] = None
    prompt_cacher: Any = None
    token_budget: Any = None
    model_cascader: Any = None
    speculative_gen: Any = None
    streaming_validator: Any = None
    dependency_injector: Any = None
    adaptive_temp: Any = None
    eval_dataset: Any = None
    tdd_generator: Any = None
    diff_generator: Any = None

    # HITL gate (FIX-1: fail-closed by default, no silent auto-approve)
    hitl: Optional[HumanInTheLoop] = None

    # Accessory services (rarely used, kept here for reference)
    session_watcher: Any = None
    persona_manager: Any = None
    memory_manager: Any = None
    bm25_search: Any = None
    reranker: Any = None
    hybrid_pipeline: Any = None
    a2a_manager: Any = None
    rate_limiter: Any = None
    lifecycle_manager: Any = None
    knowledge_base: Any = None
    query_expander: Any = None
    token_optimizer: Any = None
    red_team: Any = None
    task_verifier: Any = None
    accountability: Any = None
    agent_safety: Any = None

    @property
    def gate_active(self) -> bool:
        """Return True if the verification gate is wired and ready."""
        return self.verification_gate is not None

    async def shutdown(self) -> None:
        """Release all container-managed resources.

        Order matters — dependent services are shut down before their providers.
        After this call, the container should not be reused.
        """
        logger.debug("ServiceContainer shutting down...")

        # 1. Stop session lifecycle scheduler (no-op if never started)
        if self.lifecycle_manager is not None:
            try:
                if hasattr(self.lifecycle_manager, "stop"):
                    await self.lifecycle_manager.stop()
            except Exception as e:
                logger.warning("Failed to stop lifecycle manager: %s", e)

        # 2. Flush telemetry store
        if self.telemetry_store is not None:
            try:
                if hasattr(self.telemetry_store, "flush"):
                    await self.telemetry_store.flush()
            except Exception as e:
                logger.warning("Failed to flush telemetry store: %s", e)

        # 3. Close cache (aiosqlite background thread yield)
        if self.cache is not None:
            try:
                await self.cache.close()
                await asyncio.sleep(0)
            except Exception as e:
                logger.warning("Failed to close cache: %s", e)

        # 4. Close state manager (aiosqlite background thread yield)
        if self.state_mgr is not None:
            try:
                await self.state_mgr.close()
                await asyncio.sleep(0)
            except Exception as e:
                logger.warning("Failed to close state manager: %s", e)

        # 5. Close semantic cache
        if self.semantic_cache is not None:
            try:
                if hasattr(self.semantic_cache, "close"):
                    await self.semantic_cache.close()
            except Exception as e:
                logger.warning("Failed to close semantic cache: %s", e)

        # 6. Stop event bus. UnifiedEventBus exposes stop(), not close() — the
        # old close()-only probe was always False, so the bus was silently
        # skipped and its _process_loop task outlived the container.
        if self.event_bus is not None:
            try:
                stopper = getattr(self.event_bus, "stop", None) or getattr(
                    self.event_bus, "close", None
                )
                if stopper is not None:
                    await stopper()
            except Exception as e:
                logger.warning("Failed to stop event bus: %s", e)

        # 7. Close LLM client connection pools
        if self.client is not None:
            try:
                if hasattr(self.client, "close"):
                    await self.client.close()
            except Exception as e:
                logger.warning("Failed to close LLM client: %s", e)

    # Lazy-init cache for optional services. Managed by get_or_create().
    _lazy_cache: dict[str, Any] = field(default_factory=dict)

    def get_or_create(self, name: str, factory: Callable[[], Any]) -> Any:
        """Lazy-init cache for optional services.

        Returns a cached instance if already created, otherwise calls factory,
        stores the result, and returns it. Safe under asyncio's single-threaded
        event loop (synchronous factory is atomic between check and set).
        """
        if name not in self._lazy_cache:
            self._lazy_cache[name] = factory()
        return self._lazy_cache[name]

    @staticmethod
    def _build_stage(
        cls: type,
        client: Any,
        budget: Any,
        selector: Any,
        vs_sampler: Any,
        lsp_validator: Any,
        evaluator: Any,
        ara: Any,
        ara_strategy: Any,
        validator: Any,
        tests_first: Any = None,
        review_client: Any = None,
        write_reserve: Any = None,
    ) -> Any:
        """
        Build a pipeline stage by class, using its ``build_kwargs`` classmethod.

        Each stage class may define::

            @classmethod
            def build_kwargs(cls, **deps) -> dict: ...

        which returns the kwargs needed for ``cls(**kwargs)``.  If not defined,
        the stage is constructed with no arguments (zero-arg default).
        """
        deps = {
            "client": client,
            "budget": budget,
            "selector": selector,
            "vs_sampler": vs_sampler,
            "lsp_validator": lsp_validator,
            "evaluator": evaluator,
            "ara": ara,
            "ara_strategy": ara_strategy,
            "validator": validator,
            "tests_first": tests_first,
            "review_client": review_client or client,
            "write_reserve": write_reserve,
        }
        builder = getattr(cls, "build_kwargs", None)
        if builder is not None:
            kwargs = builder(**deps)
        else:
            kwargs = {}
        return cls(**kwargs)

    def wire_executor(self, execute_fn: Any, decompose_fn: Any = None) -> None:
        """Late-bind execute_fn and decompose_fn after Orchestrator.__init__ creates them."""
        if self.executor is not None and hasattr(self.executor, "execute_fn"):
            self.executor.execute_fn = execute_fn
        if (
            self.generator is not None
            and decompose_fn is not None
            and hasattr(self.generator, "decompose_fn")
        ):
            self.generator.decompose_fn = decompose_fn

    def wire_pipeline_executor(
        self,
        skill_manager: Any = None,
        taste_skill_service: Any = None,
        background_tasks: set[Any] | None = None,
        record_failure_fn: Any = None,
        record_success_fn: Any = None,
    ) -> None:
        """Late-bind engine-level deps into PipelineExecutor after Orchestrator.__init__."""
        # The authoritative health tracker is built by the engine after the stages.
        if self.pipeline is not None:
            for stage in getattr(self.pipeline, "_stages", []):
                if record_failure_fn is not None and hasattr(stage, "_record_failure_fn"):
                    stage._record_failure_fn = record_failure_fn
                if record_success_fn is not None and hasattr(stage, "_record_success_fn"):
                    stage._record_success_fn = record_success_fn
        if self.pipeline_executor is not None:
            self.pipeline_executor._skill_manager = skill_manager
            self.pipeline_executor._taste_skill_service = taste_skill_service
            if background_tasks is not None:
                self.pipeline_executor._background_tasks = background_tasks

    @classmethod
    def build(
        cls,
        budget: Budget,
        cache: Any | None = None,
        state_manager: Any | None = None,
        max_concurrency: int = 3,
        max_parallel_tasks: int = 3,
        output_dir: Path | None = None,
        telemetry_store: Any | None = None,
        budget_hierarchy: Any | None = None,
        cost_predictor: Any | None = None,
        project_context: Any | None = None,
        profiles: Any | None = None,
    ) -> ServiceContainer:
        """Factory: wire all services with their dependencies.

        This is the single place where the dependency graph is assembled.
        Callers can override individual services for testing or customization.

        Args:
            budget: Budget tracker for cost enforcement.
            cache: Optional cache adapter (defaults to DiskCache).
            state_manager: Optional state adapter (defaults to StateManager).
            max_concurrency: Maximum concurrent operations.
            max_parallel_tasks: Maximum parallel tasks.
            output_dir: Directory for output files.
            telemetry_store: Optional telemetry persistence.
            budget_hierarchy: Optional hierarchical budget.
            cost_predictor: Optional cost prediction.
            project_context: Optional project context accumulator.

        Returns:
            Fully wired ServiceContainer.
        """
        from ..audit import AuditLog
        from ..application.executor import ExecutorService
        from ..application.evaluator import EvaluatorService
        from .decomposer import Decomposer
        from .architect import Architect
        from .pipeline import TaskPipeline
        from .stages import (
            CritiqueStage,
            EvaluateStage,
            GenerateStage,
            PersuasionDefenseStage,
            PreflightStage,
            SelfConsistencyStage,
            ValidateStage,
        )
        from .validator import TaskValidator
        from ..models import Model
        from ..planner import ConstraintPlanner
        from ..preflight import PreflightValidator
        from ..state import StateManager
        from ..telemetry_store import TelemetryStore

        try:
            from ..task_guard import TaskGuard
        except ImportError:
            from ..concurrency_controller import TaskConcurrencyGuard as TaskGuard

        # Import canonical GeneratorService from services layer
        try:
            from ..services import GeneratorService
        except ImportError:
            GeneratorService = None  # type: ignore[misc]

        # Defaults
        if cache is None:
            from ..infrastructure.cache import DiskCache

            cache = DiskCache()
        if state_manager is None:
            state_manager = StateManager()

        # Profiles and telemetry — needed by UnifiedClient below
        if profiles is None:
            profiles = {}
            try:
                from ..application.model_profile_builder import build_default_profiles

                profiles = build_default_profiles()
            except ImportError:
                pass

        telemetry = TelemetryCollector(profiles)

        # Core infrastructure
        client = UnifiedClient(cache=cache, telemetry=telemetry)
        results_lock = asyncio.Lock()
        task_guard = TaskGuard(name="tasks", max_concurrent=max_concurrency)
        tracer = Tracer("orchestrator")
        audit_log = AuditLog()
        policy_engine = PolicyEngine(audit_log=audit_log)
        models_dict = dict.fromkeys(Model, None)

        api_health: dict[Model, bool] = {}

        from ..application.policy_guard import PolicyGuard

        from ..application.model_profile_builder import decision_model_profile
        from ..domain.decision_model import REQUIREMENT_CHECKERS

        # Beside the profiles and not among them: the selector must not pick these models.
        policy_guard = PolicyGuard(
            engine=policy_engine,
            profiles=profiles,
            unrouted={m: decision_model_profile(m) for m in REQUIREMENT_CHECKERS},
        )
        client.enforce_policy = policy_guard.enforce
        client.policy_allows = policy_guard.allows
        client.forbids_training = policy_guard.forbids_training

        # New Domain Services (Phase 2 refactor)
        try:
            from ..infrastructure.adapters.config_adapter import JsonConfigAdapter
            from ..domain.services.config_services import (
                RoutingService,
                CostService,
                ConfigurationService,
            )

            config_adapter = JsonConfigAdapter()
            routing_service = RoutingService(config_adapter)
            cost_service = CostService(config_adapter)
            config_service = ConfigurationService(config_adapter)

            from .state_coordinator import StateCoordinator
            from .context_service import ContextService

            state_coordinator = StateCoordinator()
            context_service = ContextService()
        except ImportError:
            logger.warning("Failed to load new domain services (Phase 2)")
            routing_service = None
            cost_service = None
            config_service = None
            state_coordinator = None
            context_service = None

        # Wired helpers
        planner = ConstraintPlanner(
            profiles=profiles, policy_engine=policy_engine, api_health=api_health
        )
        from ..crosscutting.config import flags as _acr_flags

        _wire_acr_backend(planner, _acr_flags)

        selector = ModelSelector(
            api_health=api_health,
            routing_service=routing_service,
            cost_service=cost_service,
            # A model that no configured key can reach is as unusable as a refused one.
            allows_fn=client.allows,
        )

        tiered_router = TieredModelRouter(
            api_health=api_health,
            routing_service=routing_service,
            cost_service=cost_service,
            adaptive_router=None,  # wired later if needed
        )

        def get_available_models(task_type: object = None) -> list[Model]:
            models = selector.available_models(task_type)  # type: ignore[arg-type]
            last_resort = None if models else selector.select(task_type)  # type: ignore[arg-type]
            return models or ([last_resort] if last_resort else [])

        # WBS-1: Verification gate with default checks and policy
        verification_gate = None
        verification_policy = None
        try:
            import os as _os

            from ..application.verification_gate import VerificationGate
            from ..domain.verification import CheckOutcome, VerificationPolicy
            from ..infrastructure.verification_checks import default_checks

            gate_checks = default_checks()

            # E-6: test execution participates in the gate. ORCH_TEST_GATE:
            #   off      — test_execution check removed entirely
            #   shadow   — check runs, receipts recorded, score unaffected
            #              (default for one release — plan §E-6 rollout)
            #   enforce  — failing suite floors the score at FAIL_SCORE_FLOOR
            test_gate_mode = _os.environ.get("ORCH_TEST_GATE", "shadow").lower()
            gate_non_blocking: set[str] = set()
            if test_gate_mode == "off":
                gate_checks = [c for c in gate_checks if c.name != "test_execution"]
            elif test_gate_mode == "shadow":
                gate_non_blocking = {"test_execution"}
            logger.info(
                "E-6: ORCH_TEST_GATE=%s (test_execution %s)",
                test_gate_mode,
                "blocking" if test_gate_mode == "enforce" else "shadow",
            )

            policy_checks = {
                "syntax": CheckOutcome.REQUIRED,
                "security": CheckOutcome.REQUIRED,
                "build": CheckOutcome.RECOMMENDED,
                "lint": CheckOutcome.RECOMMENDED,
                "type_check": CheckOutcome.RECOMMENDED,
            }
            if test_gate_mode != "off":
                policy_checks["test_execution"] = CheckOutcome.REQUIRED  # E-6

            verification_policy = VerificationPolicy(
                checks=policy_checks,
                task_types=None,  # applies to all task types
            )

            verification_gate = VerificationGate(checks=gate_checks, policy=verification_policy)
            logger.info(
                "WBS-1: VerificationGate wired with %d checks and default policy",
                len(gate_checks),
            )
        except ImportError as exc:
            logger.warning(
                "WBS-1: VerificationGate initialization FAILED — verification disabled: %s", exc
            )
            verification_gate = None
            gate_non_blocking = set()

        # Services (wrapped in type: ignore for optional dependencies)
        executor = ExecutorService(
            execute_fn=None,  # assigned later by Orchestrator
            guard=task_guard,
            telemetry=telemetry,
        )
        from ..application.budgeted_client import BudgetedClient
        from ..application.write_reserve import WriteReserve

        write_reserve = WriteReserve(budget)
        evaluator = EvaluatorService(
            client=client,
            budget=budget,
            get_models_fn=get_available_models,
            telemetry=telemetry,
            verification_gate=verification_gate,
            gate_non_blocking=gate_non_blocking,
            write_reserve=write_reserve,
        )
        generator = GeneratorService(
            decompose_fn=None,  # assigned later
        )

        # Engine core components
        review_client = BudgetedClient(client, budget, "cross_review")
        decomposer = Decomposer(client=client, selector=selector, tracer=tracer)
        architect = Architect(client=BudgetedClient(client, budget, "decomposition"))

        # Preflight + validator
        preflight_validator = PreflightValidator()

        # LSP validator (CodeWhale Phase 1 — post-generation diagnostics)
        lsp_validator = None
        try:
            from ..infrastructure.lsp_validator import LspValidator

            lsp_validator = LspValidator(timeout_seconds=30)
            known = lsp_validator.available_servers()
            if known:
                logger.info("LSP servers available: %s", ", ".join(sorted(known)))
            else:
                logger.info("No LSP servers found on PATH — LSP validation disabled")
                lsp_validator = None
        except Exception as exc:
            logger.debug("LspValidator not available: %s", exc)

        # Unified Event System integration
        hook_registry: HookRegistryPort
        event_bus: EventPort
        try:
            from ..unified_events.core import UnifiedEventBus

            # event_bus  → async face (publish DomainEvents)
            # hook_registry → sync face (fire lifecycle hooks)
            # They share the same underlying object; .sync_hooks just narrows the type.
            event_bus = UnifiedEventBus()
            hook_registry = event_bus.sync_hooks
        except ImportError:
            # Fallback to domain null-adapters if unified_events is not reachable
            hook_registry = NullHookRegistry()
            event_bus = NullEventBus()

        validator = TaskValidator(
            client=client,
            budget=budget,
            preflight_validator=preflight_validator,
            hook_registry=hook_registry,
        )

        # ARA integration
        try:
            from ..ara_integration import create_ara_integration

            ara = create_ara_integration(
                client=BudgetedClient(client, budget, "evaluation"),
                cache=cache,
                telemetry=telemetry,
                enabled=True,
                auto_select=True,
            )
        except ImportError:
            ara = None

        try:
            from ..ara_execution_strategy import ARAExecutionStrategy

            ara_strategy = ARAExecutionStrategy(ara_integration=ara)
        except ImportError:
            ara_strategy = None

        # ── Health tracker, budget enforcer, resumption (extracted from engine.py) ──
        health_tracker = None
        budget_enforcer = None
        resumption_service = None
        try:
            from ..application.model_health_tracker import ModelHealthTracker

            # dashboard / adaptive_router are not yet built at this point in the
            # container; the engine rebuilds the authoritative tracker with the
            # real bridges later. Construct with the actual signature here
            # (policy_engine is NOT a ModelHealthTracker arg).
            health_tracker = ModelHealthTracker(
                dashboard=None,
                adaptive_router=None,
                state_mgr=state_manager,
            )
        except (ImportError, TypeError):
            # Optional component: never let a wiring mismatch abort engine build.
            pass
        try:
            from ..application.resumption_service import ResumptionService

            # Requires engine-level callables (execute_task_fn / determine_final_
            # status_fn) not available here; the engine builds the authoritative
            # instance in __init__. Degrade to None if it can't be constructed.
            resumption_service = ResumptionService()  # type: ignore[call-arg]
        except (ImportError, TypeError):
            pass

        # VerbalizedSampler: wire via port to break engine_core→application cycle
        vs_sampler = None
        try:
            from ..application.verbalized_sampling import VerbalizedSampler

            vs_sampler = VerbalizedSampler(client=client, budget=budget)
        except ImportError:
            logger.debug("VerbalizedSampler not available — VS features disabled")

        from ..application.testing.tests_first import TestsFirstService

        def build_test_tools() -> tuple[Any, Any]:
            from ..infrastructure.sandboxes import resolve_sandbox
            from ..infrastructure.test_runners import build_suite_tools

            # Docker or nothing: this runs code that nobody has read. It raises when
            # Docker is not there, also if ORCH_SANDBOX_TIER asks for a subprocess.
            sandbox = resolve_sandbox(tier="docker")
            return sandbox, build_suite_tools(sandbox)

        tests_first = TestsFirstService(client, budget, selector, build_test_tools)

        # Pipeline with all stages — discover via entry points, fall back to hardcoded
        discovered = _discover_stages()
        if discovered:
            # `stage_cls`, not `cls`: this is a @classmethod, so `cls` is
            # ServiceContainer (which owns the _build_stage staticmethod).
            # Naming the loop variable `cls` shadowed it, so the lookup landed
            # on a stage class and every build raised AttributeError.
            stages: list[Any] = [
                cls._build_stage(
                    stage_cls,
                    client,
                    budget,
                    selector,
                    vs_sampler,
                    lsp_validator,
                    evaluator,
                    ara,
                    ara_strategy,
                    validator,
                    tests_first,
                    review_client,
                    write_reserve,
                )
                for stage_cls in discovered
            ]
        else:
            stages = [
                GenerateStage(
                    client=client,
                    budget=budget,
                    selector=selector,
                    vs_sampler=vs_sampler,
                    tests_first=tests_first,
                    write_reserve=write_reserve,
                ),
                EvaluateStage(evaluator=evaluator),
                ValidateStage(),
                PersuasionDefenseStage(**PersuasionDefenseStage.build_kwargs(ara=ara)),
                PreflightStage(validator=validator, tests_first=tests_first),
                CritiqueStage(
                    client=review_client,
                    get_reviewer_fn=selector.reviewer,
                    lsp_validator=lsp_validator,
                    vs_sampler=vs_sampler,
                    write_reserve=write_reserve,
                ),
                SelfConsistencyStage(
                    ara_strategy=ara_strategy,
                    write_reserve=write_reserve,
                ),
            ]

        # ConstitutionGate — always prepended as phase -1, so run_project()
        # can swap in a per-run constitution later (e.g. --from-speckit,
        # where the constitution is parsed from an external artifact after
        # container build, not from .orchestrator/constitution.json).
        # ConstitutionGate.process() is a no-op when the active constitution
        # is empty, so this has zero behavioural cost for the common case.
        constitution_gate: Any = None
        try:
            from .stages import ConstitutionGate
            from ..infrastructure.constitution_loader import ConstitutionLoader

            _constitution = ConstitutionLoader().get()
            constitution_gate = ConstitutionGate(constitution=_constitution)
            stages.insert(0, constitution_gate)
            if (
                _constitution.protect_paths
                or _constitution.forbidden_imports
                or _constitution.require_tests
            ):
                logger.info(
                    "ConstitutionGate active: %d protected paths, %d forbidden imports, require_tests=%s",
                    len(_constitution.protect_paths),
                    len(_constitution.forbidden_imports),
                    _constitution.require_tests,
                )
        except Exception as exc:
            logger.debug("ConstitutionGate not wired: %s", exc)

        pipeline = TaskPipeline(stages)

        # NexusScope: wrap pipeline with profiling if enabled. Before anything below
        # takes a reference to the pipeline, or the wrapper would never run.
        import os as _os

        if _os.getenv("ORCHESTRATOR_PROFILING", "0") == "1":
            try:
                from ..infrastructure.nexusscope.pipeline_hook import ProfilingTaskPipeline as _PTP
                from ..infrastructure.nexusscope import get_profiler as _get_ns

                pipeline = _PTP(pipeline._stages, profiler=_get_ns())
            except (ImportError, ValueError) as exc:  # ValueError: a bad NEXUSSCOPE_* setting
                logger.warning("Profiling is off: %s", exc)

        # PipelineExecutor — wraps pipeline with context enrichment
        # skill_manager and taste_skill_service are late-bound via wire_pipeline_executor
        pipeline_executor = None
        try:
            from .pipeline_executor import PipelineExecutor as _PipelineExecutor

            requirement_check = None
            from ..crosscutting.config import flags as _check_flags

            if _check_flags.requirement_check_enabled:
                from ..application.requirement_check import RequirementCheck

                requirement_check = RequirementCheck(client, budget)
            pipeline_executor = _PipelineExecutor(
                pipeline=pipeline,
                selector=selector,
                client=client,
                requirement_check=requirement_check,
            )
            logger.debug("PipelineExecutor wired in ServiceContainer")
        except ImportError:
            logger.debug("PipelineExecutor not available — will be created after __init__")

        # State management
        if telemetry_store is None:
            telemetry_store = TelemetryStore()

        # No dependency resolver: ProjectPlanner falls back to its own ordering.
        dep_resolver = None

        # New Domain Services (Phase 3 refactor: Planning and Execution)
        from .project_planner import ProjectPlanner
        from .pipeline_runner import PipelineRunner

        project_planner = ProjectPlanner(dep_resolver=dep_resolver)
        pipeline_runner = PipelineRunner(
            pipeline=pipeline,
            planner=project_planner,
            max_parallel_tasks=max_parallel_tasks,
            event_bus=event_bus,
            dashboard=None,  # wired later
            budget=budget,
            write_reserve=write_reserve,
        )

        # Semantic cache — real SemanticCache wired by Orchestrator if needed;
        # None here so callers must guard with `if self._semantic_cache is not None`.
        semantic_cache = None

        # Adaptive router — real AdaptiveRouter wired by Orchestrator if needed;
        # None here so callers must guard with `if self._adaptive_router is not None`.
        adaptive_router = None

        # Observability service
        observability = None
        try:
            from ..services import ObservabilityService

            observability = ObservabilityService()
        except ImportError:
            pass

        # HITL gate (FIX-1) — channel resolved at request time via env/DI
        from ..hitl.gate import HumanInTheLoop

        hitl = HumanInTheLoop()  # no channel → fail-closed unless ORCH_HITL_AUTOAPPROVE=true

        # Circuit breaker registry
        # The client's own per-model registry, so routing sees what the client trips.
        cb_registry = client.circuit_breakers

        # ── Inline infra imports (consolidated from engine.py) ────────────
        # SkillStore with SkillDbAdapter
        skill_store = None
        try:
            from ..crosscutting.config import flags as _flags

            if _flags.skill_optimization_enabled:
                from ..infrastructure.skill_store_adapter import SkillDbAdapter
                from ..application.skill_store import SkillStore

                skill_store = SkillStore(SkillDbAdapter())
        except Exception:
            pass

        # TelemetrySnapshotter
        snapshotter = None
        try:
            from ..infrastructure.telemetry_snapshotter import TelemetrySnapshotter

            snapshotter = TelemetrySnapshotter(
                telemetry_store=telemetry_store,
                get_active_profiles_fn=lambda: [
                    (p.model, p)
                    for p in (planner._profiles if planner else {}).values()
                    if getattr(p, "call_count", 0) >= 1
                ],
            )
        except Exception:
            pass

        # Phase 6 (E-9/E-10/E-11/E-12): green-anchored refinement.
        # Mechanical tier always registers; structural/performance operators
        # also register but are inert unless ORCH_REFINE=full opts them in
        # (structural) and additionally ORCH_REFINE_PERFORMANCE=1 (performance)
        # — the service's own tier gate, not a conditional registration here.
        refinement_service = None
        try:
            from ..application.refinement.operators.dead_code import DeadCodeOperator
            from ..application.refinement.operators.deduplicate import DeduplicateOperator
            from ..application.refinement.operators.extract_function import (
                ExtractFunctionOperator,
            )
            from ..application.refinement.operators.flatten_nesting import (
                FlattenNestingOperator,
            )
            from ..application.refinement.operators.formatter import FormatterOperator
            from ..application.refinement.operators.performance import PerformanceOperator
            from ..application.refinement.service import RefinementService
            from ..infrastructure.metrics.bench_runner import PytestBenchmarkRunner
            from ..infrastructure.metrics.collector import collect_snapshot
            from ..infrastructure.sandboxes import resolve_sandbox
            from ..infrastructure.test_runners import get_runner
            from ..tdd_config import get_tdd_profile

            _ref_sandbox = resolve_sandbox()
            _ref_runner = get_runner("pytest", sandbox=_ref_sandbox)
            refinement_service = RefinementService(
                runner=_ref_runner,
                materializer=None,
                collect_snapshot=collect_snapshot,
                event_bus=event_bus,
            )
            refinement_service.register_operator(DeadCodeOperator())
            refinement_service.register_operator(FormatterOperator())

            # Structural + performance tiers reuse the same LLM client already
            # wired for the rest of the pipeline (Ports & Adapters — operators
            # depend on the RefactorClientPort shape, not on UnifiedClient).
            _refactor_model_id = get_tdd_profile("balanced").get_model("refactoring", "balanced")
            _refactor_model = Model(_refactor_model_id)
            refinement_service.register_operator(
                ExtractFunctionOperator(client=client, model=_refactor_model)
            )
            refinement_service.register_operator(
                FlattenNestingOperator(client=client, model=_refactor_model)
            )
            refinement_service.register_operator(
                DeduplicateOperator(client=client, model=_refactor_model)
            )
            refinement_service.register_operator(
                PerformanceOperator(
                    client=client,
                    model=_refactor_model,
                    benchmark=PytestBenchmarkRunner(),
                )
            )
            logger.info(
                "Phase 6: RefinementService wired with %d operator(s)",
                len(refinement_service.operators),
            )
        except Exception as exc:
            logger.warning("Phase 6: RefinementService unavailable: %s", exc)
            refinement_service = None

        return cls(
            budget=budget,
            client=client,
            # Both are built above as concrete adapters (DiskCache / StateManager)
            # that satisfy their port protocols; the locals are typed Any|None.
            cache=cast("CachePort", cache),
            state_mgr=cast("StatePort", state_manager),
            task_guard=task_guard,
            results_lock=results_lock,
            selector=selector,
            tiered_router=tiered_router,
            telemetry=telemetry,
            tracer=tracer,
            policy_engine=policy_engine,
            planner=planner,
            preflight_validator=preflight_validator,
            hook_registry=hook_registry,
            validator=validator,  # type: ignore[arg-type]
            decomposer=decomposer,
            architect=architect,
            executor=executor,
            policy_guard=policy_guard,
            evaluator=evaluator,
            refinement_service=refinement_service,
            generator=generator,
            ara=ara,
            ara_strategy=ara_strategy,
            pipeline=pipeline,
            pipeline_executor=pipeline_executor,
            dep_resolver=dep_resolver,
            health_tracker=health_tracker,
            budget_enforcer=budget_enforcer,
            resumption_service=resumption_service,
            event_bus=event_bus,
            adaptive_router=adaptive_router,
            routing_service=routing_service,
            cost_service=cost_service,
            config_service=config_service,
            state_coordinator=state_coordinator,
            context_service=context_service,
            project_planner=project_planner,
            pipeline_runner=pipeline_runner,
            telemetry_store=telemetry_store,
            semantic_cache=semantic_cache,
            cache_optimizer=None,
            cost_predictor=cost_predictor,
            budget_hierarchy=budget_hierarchy,
            output_dir=output_dir,
            git_integration=None,
            observability=observability,
            cb_registry=cb_registry,
            hitl=hitl,
            skill_store=skill_store,
            snapshotter=snapshotter,
            constitution_gate=constitution_gate,
            project_probe=build_project_probe(),
        )


# Lazy-init helpers for accessory services
class LazyServices:
    """Container for rarely-used accessory services.

    These are initialized on first access (property pattern) rather than
    eagerly during Orchestrator.__init__.
    """

    def __init__(self) -> None:
        self._cache: dict[str, Any] = {}

    def get(self, name: str, factory: type) -> Any:
        if name not in self._cache:
            self._cache[name] = factory()
        return self._cache[name]
