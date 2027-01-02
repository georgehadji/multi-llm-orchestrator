"""
Domain Ports — Abstract Interfaces (Protocols)
================================================
Defines the boundary between the application core and infrastructure adapters.

Satisfied by: orchestrator.infrastructure.cache.DiskCache (implements CachePort)
             orchestrator.infrastructure.state.StateManager (implements StatePort)

Pattern: Structural subtyping via typing.Protocol
  Concrete adapters satisfy protocols implicitly — no ABC registration needed.

NullAdapters for testing:
  NullCache   — every get() misses, put() is a no-op
  NullState   — in-memory dict-based store
  NullEventBus — discards all published events
"""

from __future__ import annotations

import contextlib
from collections.abc import AsyncIterator, Mapping
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..models import ProjectState

if TYPE_CHECKING:
    from ..models import Model, TaskType
    from .readiness import AppArchetype, RequirementOutcome
    from .refinement import MetricSnapshot
    from .testing_models import IsolationLevel, SuiteReport, TestSelection, Workspace

# NOTE — project-level locking history. d89b7ff (2026-07-28) declared
# `acquire_project_lock` / `release_project_lock` on CachePort and StatePort; they
# were removed on 2026-09-05 because nothing called them and no adapter
# implemented them, while @runtime_checkable made every implementation fail
# `isinstance(x, CachePort/StatePort)`. The lock is back on StatePort only, as
# `project_lease`, because the engine now calls it for every run
# (Orchestrator._project_lock) — and with the adapter implementations
# (StateManager, NullState) and contention tests in tests/contracts/test_state_port.py
# that the removal note asked for.


# ─────────────────────────────────────────────────────────────────────────────
# CachePort
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class CachePort(Protocol):
    """Read/write LLM response cache. Satisfied by DiskCache."""

    async def get(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        system: str | None,
        temperature: float,
    ) -> Any | None: ...

    async def put(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        response: Any,
        tokens_input: int,
        tokens_output: int,
        system: str | None,
        temperature: float,
    ) -> None: ...

    async def close(self) -> None: ...


# ─────────────────────────────────────────────────────────────────────────────
# StatePort
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class StatePort(Protocol):
    """Persistent project state store. Satisfied by StateManager."""

    async def save_project(self, project_id: str, state: ProjectState) -> None: ...
    async def load_project(self, project_id: str) -> ProjectState | None: ...
    async def save_checkpoint(self, project_id: str, task_id: str, state: ProjectState) -> None: ...
    async def save_circuit_breaker_state(self, model_name: str, failure_count: int) -> None: ...
    async def load_circuit_breaker_state(
        self, max_age_seconds: float | None = None
    ) -> dict[str, int]: ...
    async def close(self) -> None: ...

    def project_lease(self, project_id: str) -> AbstractAsyncContextManager[bool]:
        """Hold the project lock for the block; yields False if another run holds it."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# EventPort
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class EventPort(Protocol):
    """Async event bus. Satisfied by ProjectEventBus."""

    async def publish(self, event: Any) -> None: ...


# ─────────────────────────────────────────────────────────────────────────────
# ConfigPort
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class ConfigPort(Protocol):
    """Architectural configuration store. Satisfied by ConfigAdapter."""

    def get_routing(self) -> dict[str, list[str]]: ...
    def get_fallbacks(self) -> dict[str, str]: ...
    def get_thresholds(self) -> dict[str, float]: ...
    def get_limits(self) -> dict[str, int]: ...


# ─────────────────────────────────────────────────────────────────────────────
@runtime_checkable
class LLMClient(Protocol):
    """Minimal async LLM call interface for application-layer services.
    Satisfied by: orchestrator.api_clients.UnifiedClient
    """

    async def call(
        self,
        model: Any,
        prompt: str,
        system: str | None = "",
        max_tokens: int = 1500,
        temperature: float = 0.3,
        **kwargs: Any,
    ) -> Any: ...


# ─────────────────────────────────────────────────────────────────────────────
# Application-layer service ports (P2-1)
# These are satisfied by the concrete service classes wired in ServiceContainer.
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class PlannerPort(Protocol):
    """Model selection service. Satisfied by ModelSelector."""

    def available_models(self, task_type: TaskType) -> list[Model]: ...
    def select(self, task_type: TaskType) -> Model | None: ...


@runtime_checkable
class TelemetryPort(Protocol):
    """Metrics recorder. Satisfied by TelemetryCollector.

    The LLM client records each call it makes. Do not record the same call again.
    """

    def record_call(
        self,
        model: Model,
        latency_ms: float,
        cost_usd: float,
        success: bool = True,
        quality_score: float | None = None,
    ) -> None: ...

    def record_quality(self, model: Model, quality_score: float) -> None: ...


@runtime_checkable
class TracingPort(Protocol):
    """Distributed tracing. Satisfied by Tracer.

    Only the methods used by application-layer services are declared here.
    """

    def trace(self, name: str, attributes: dict[str, Any] | None = None) -> Any:
        """Context manager for trace spans."""
        ...


@runtime_checkable
class PolicyEnginePort(Protocol):
    """Policy evaluation. Satisfied by PolicyEngine."""

    def evaluate(self, job_spec: Any, profile: Any) -> Any: ...


@runtime_checkable
class HookRegistryPort(Protocol):
    """Synchronous lifecycle hook dispatch. Satisfied by HookRegistry."""

    def fire(self, event: Any, **kwargs: Any) -> None: ...
    def add(self, event: Any, callback: Any) -> None: ...


@runtime_checkable
class ValidatorPort(Protocol):
    """Task output validation. Satisfied by TaskValidator."""

    async def validate(self, task: Any, output: str) -> bool: ...


@runtime_checkable
class TaskExecutorPort(Protocol):
    """Task execution dispatcher. Satisfied by PipelineRunner / TaskPipeline.

    Decouples task executors (WebsiteGenerator, etc.) from the concrete
    engine._execute_task() private method.
    """

    async def execute(self, task: Any) -> Any:
        """Execute a single task and return a TaskResult-like object."""
        ...


class TaskExecutorAdapter:
    """Wraps any async callable to satisfy ``TaskExecutorPort``.

    Useful for injecting a pre-existing function as a ``TaskExecutorPort``
    without creating a closure or a partial.

    Usage::

        adapter = TaskExecutorAdapter(engine._execute_task)
        await adapter.execute(task)

    """

    def __init__(self, execute_fn: Any) -> None:
        self._execute_fn = execute_fn

    async def execute(self, task: Any) -> Any:
        return await self._execute_fn(task)


# ─────────────────────────────────────────────────────────────────────────────
# NullAdapters — lightweight no-op implementations for testing
# ─────────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────────
# TaskQueuePort  (work-queue abstraction for horizontal scaling)
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class TaskQueuePort(Protocol):
    """Async work-queue for task dispatch and execution.

    Satisfied by: orchestrator.kanban.board.KanbanBoard
    Enables swapping the queue backend (Kanban → Redis, RabbitMQ, etc.)
    without changing dispatcher or engine code.
    """

    async def enqueue(self, project_spec: Any, priority: int = 0) -> str: ...
    async def claim_next(self, assignee: str) -> Any | None: ...
    async def complete(self, task_id: str, result: Any | None = None) -> bool: ...
    async def record_failure(self, task_id: str, error: str = "") -> bool: ...
    async def list_tasks(self, status: str | None = None, limit: int = 50) -> list[Any]: ...
    async def get_stats(self) -> dict[str, Any]: ...
    async def update_status(self, task_id: str, status: str, result: Any | None = None) -> bool: ...


# ─────────────────────────────────────────────────────────────────────────────
# SkillStorePort  (SkillOpt — self-improving skill system)
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class SkillStorePort(Protocol):
    """Persistence layer for skill documents and training trajectories.

    Satisfied by: orchestrator.application.skill_store.SkillStore
    """

    async def save_trajectory(self, t: Any) -> None: ...
    async def load_trajectories(self, task_type: Any, limit: int = 50) -> list[Any]: ...
    async def save_skill(
        self, task_type: Any, skill_doc: str, score: float, epoch: int
    ) -> None: ...
    async def load_best_skill(self, task_type: Any) -> tuple[str, float, int] | None: ...
    async def save_negative_feedback(
        self, task_type: Any, patches: list[Any], reason: str
    ) -> None: ...
    async def load_negative_feedback(self, task_type: Any, limit: int = 20) -> list[dict]: ...  # type: ignore[type-arg]
    async def close(self) -> None: ...


class NullSkillStore:
    """No-op SkillStore for testing. All writes are discarded."""

    async def save_trajectory(self, t: Any) -> None:
        pass

    async def load_trajectories(self, task_type: Any, limit: int = 50) -> list[Any]:
        return []

    async def save_skill(self, task_type: Any, skill_doc: str, score: float, epoch: int) -> None:
        pass

    async def load_best_skill(self, task_type: Any) -> None:
        return None

    async def save_patches(
        self, task_type: Any, epoch: int, patches: list[Any], accepted: bool
    ) -> None:
        pass

    async def save_negative_feedback(self, task_type: Any, patches: list[Any], reason: str) -> None:
        pass

    async def load_negative_feedback(self, task_type: Any, limit: int = 20) -> list[dict]:  # type: ignore[type-arg]
        return []

    async def close(self) -> None:
        pass


class NullCache:
    """No-op cache. Every get() misses, put() is a no-op."""

    async def get(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        system: str | None,
        temperature: float,
    ) -> None:
        return None

    async def put(
        self,
        model_id: str,
        prompt: str,
        max_tokens: int,
        response: Any,
        tokens_input: int,
        tokens_output: int,
        system: str | None,
        temperature: float,
    ) -> None:
        pass

    async def close(self) -> None:
        pass


class NullState:
    """In-memory state store. Not durable across runs."""

    def __init__(self) -> None:
        self._store: dict[str, ProjectState] = {}
        self._checkpoints: dict[str, ProjectState] = {}
        self._leased: set[str] = set()

    @contextlib.asynccontextmanager
    async def project_lease(self, project_id: str) -> AsyncIterator[bool]:
        """In-process exclusive lease; there is no other process to contend with."""
        if project_id in self._leased:
            yield False
            return
        self._leased.add(project_id)
        try:
            yield True
        finally:
            self._leased.discard(project_id)

    async def save_project(self, project_id: str, state: ProjectState) -> None:
        self._store[project_id] = state

    async def load_project(self, project_id: str) -> ProjectState | None:
        return self._store.get(project_id)

    async def save_checkpoint(self, project_id: str, task_id: str, state: ProjectState) -> None:
        self._checkpoints[f"{project_id}:{task_id}"] = state

    async def save_circuit_breaker_state(self, model_name: str, failure_count: int) -> None:
        pass  # NullState doesn't persist circuit breaker state

    async def load_circuit_breaker_state(
        self, max_age_seconds: float | None = None
    ) -> dict[str, int]:
        return {}

    async def close(self) -> None:
        pass


class NullHookRegistry:
    """No-op hook registry. fire() and add() are silent no-ops."""

    def fire(self, event: Any, **kwargs: Any) -> None:
        pass

    def add(self, event: Any, callback: Any) -> None:
        pass


class NullEventBus:
    """No-op event bus. publish() discards all events."""

    async def publish(self, event: Any) -> None:
        pass


class NullConfig:
    """No-op config. Returns empty defaults."""

    def get_routing(self) -> dict[str, list[str]]:
        return {}

    def get_fallbacks(self) -> dict[str, str]:
        return {}

    def get_thresholds(self) -> dict[str, float]:
        return {}

    def get_limits(self) -> dict[str, int]:
        return {}


class NullLLMClient:
    """No-op LLM client. call() returns empty response."""

    async def call(
        self,
        model: Any,
        prompt: Any,
        system: str = "",
        max_tokens: int = 1500,
        temperature: float = 0.3,
        timeout: int = 120,
        **kwargs: Any,
    ) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(text="", cost_usd=0.0, input_tokens=0, output_tokens=0)


class NullPlanner:
    """No-op planner. Returns None."""

    def available_models(self, task_type: Any) -> list[Any]:
        return []

    def select(self, task_type: Any) -> Any:
        return None


class NullTelemetry:
    """No-op telemetry. record_call() is a silent no-op."""

    def record_call(
        self,
        model: Any,
        latency_ms: float = 0.0,
        cost_usd: float = 0.0,
        success: bool = True,
        quality_score: float | None = None,
    ) -> None:
        pass

    def record_quality(self, model: Any, quality_score: float) -> None:
        pass


class NullPolicyEngine:
    """No-op policy engine. evaluate() returns None."""

    def evaluate(self, job_spec: Any, profile: Any) -> Any:
        return None


class NullValidator:
    """No-op validator. validate() always returns True."""

    async def validate(self, task: Any, output: str) -> bool:
        return True


class NullTaskQueue:
    """No-op task queue. enqueue() returns '', other methods return defaults."""

    async def enqueue(self, project_spec: Any, priority: int = 0) -> str:
        return ""

    async def claim_next(self, assignee: str) -> Any:
        return None

    async def complete(self, task_id: str, result: Any = None) -> bool:
        return True

    async def record_failure(self, task_id: str, error: str = "") -> bool:
        return True

    async def list_tasks(self, status: Any = None, limit: int = 50) -> list[Any]:
        return []

    async def get_stats(self) -> dict[str, int]:
        return {"queued": 0, "running": 0, "completed": 0, "failed": 0}

    async def update_status(self, task_id: str, status: str, result: Any = None) -> bool:
        return True


# ─────────────────────────────────────────────────────────────────────────────
# LSPValidatorPort  (CodeWhale Phase 1 — deterministic post-generation validation)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass
class LSPDiagnostic:
    """A single diagnostic from a language server (pyright, tsc, gopls, etc.)."""

    severity: str = "error"  # "error" | "warning" | "information" | "hint"
    message: str = ""
    line: int = 0  # 1-indexed
    column: int = 0  # 1-indexed
    source: str = ""  # e.g. "pyright", "tsc"
    code: str = ""  # e.g. "reportUndefinedVariable"


# ── Domain-layer utility functions for LSP diagnostics ────────────────────────
# These operate only on LSPDiagnostic (a domain type) and str/list,
# so they belong in the domain layer — not infrastructure.


def lsp_diagnostics_summary(diags: list[LSPDiagnostic]) -> str:
    """Build a human-readable summary of diagnostics for prompt injection."""
    if not diags:
        return ""

    errors = [d for d in diags if d.severity == "error"]
    warnings = [d for d in diags if d.severity == "warning"]

    parts: list[str] = []
    if errors:
        parts.append(f"### {len(errors)} Error(s)")
        for e in errors[:10]:
            code_str = f" ({e.code})" if e.code else ""
            parts.append(f"- L{e.line}:{e.column} {e.message}{code_str}")
        if len(errors) > 10:
            parts.append(f"- ... and {len(errors) - 10} more errors")

    if warnings:
        parts.append(f"### {len(warnings)} Warning(s)")
        for w in warnings[:10]:
            code_str = f" ({w.code})" if w.code else ""
            parts.append(f"- L{w.line}:{w.column} {w.message}{code_str}")
        if len(warnings) > 10:
            parts.append(f"- ... and {len(warnings) - 10} more warnings")

    return "\n".join(parts)


def lsp_inject_inline_diagnostics(
    code: str, diags: list[LSPDiagnostic], language: str = "python"
) -> str:
    """Inject diagnostics as inline comments above the flagged lines.

    Uses language-appropriate comment prefix (# for Python, // for TS/JS).
    """
    lines = code.splitlines()
    sorted_diags = sorted(diags, key=lambda d: d.line, reverse=True)

    # Comment prefix based on explicit language parameter
    prefix = "#" if language in ("python", "ruby", "bash", "shell") else "//"

    for d in sorted_diags:
        if d.severity not in ("error", "warning"):
            continue
        idx = max(0, min(d.line - 1, len(lines) - 1))
        code_str = f" ({d.code})" if d.code else ""
        comment = f"{prefix} LSP [{d.severity.upper()}]: {d.message}{code_str}"
        lines.insert(idx, comment)

    return "\n".join(lines)


@runtime_checkable
class LSPValidatorPort(Protocol):
    """Validates generated code via language server diagnostics.

    Satisfied by: orchestrator.infrastructure.lsp_validator.LspValidator
    Application layer (CritiqueCycle) imports this protocol, not the adapter.
    """

    async def validate(
        self, code: str, language: str = "python", filename: str = ""
    ) -> list[LSPDiagnostic]:
        """Validate a code string, return diagnostics.
        Writes to tempfile, runs language server, cleans up.
        """
        ...

    async def validate_file(self, filepath: str) -> list[LSPDiagnostic]:
        """Validate a file already on disk, return diagnostics."""
        ...

    def available_servers(self) -> frozenset[str]:
        """Return language IDs (e.g. 'python', 'typescript') for which a
        server binary is installed and executable.
        """
        ...


class NullLspValidator:
    """No-op fallback when LSP validation is disabled or no servers installed."""

    async def validate(
        self, code: str, language: str = "python", filename: str = ""
    ) -> list[LSPDiagnostic]:
        return []

    async def validate_file(self, filepath: str) -> list[LSPDiagnostic]:
        return []

    def available_servers(self) -> frozenset[str]:
        return frozenset()


# ─────────────────────────────────────────────────────────────────────────────
# SnapshotPort  (CodeWhale Phase 2 — content-preserving workspace snapshots)
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class SnapshotPort(Protocol):
    """Content-preserving workspace snapshots.

    Unlike CheckpointManager (which stores metadata/hashes only), this port
    stores actual file contents — enabling true `rollback()` that restores
    file state, not just metadata inspection.

    Satisfied by: orchestrator.infrastructure.snapshot_store.GitSnapshotStore
                  orchestrator.infrastructure.snapshot_store.TarSnapshotStore
    """

    async def create(
        self,
        label: str,
        source_dir: str,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Create a snapshot of source_dir, return snapshot_id.

        Args:
            label: Human-readable name (e.g. "before-refactor-main").
            source_dir: Directory whose contents to snapshot.
            metadata: Optional extra data to associate (project_id, budget, etc.).

        Returns:
            String snapshot_id (git SHA, tariff name, etc.).
        """
        ...

    async def restore(self, snapshot_id: str, target_dir: str) -> bool:
        """Restore file contents from snapshot into target_dir.

        Args:
            snapshot_id: ID returned by create().
            target_dir: Directory to restore into (created if missing).

        Returns:
            True if successful.
        """
        ...

    async def list_snapshots(
        self,
    ) -> list[dict[str, Any]]:
        """Return all snapshots with metadata.

        Returns list of dicts with keys:
            id, label, timestamp, file_count, total_size_bytes, metadata
        Sorted by timestamp descending (most recent first).
        """
        ...

    async def diff(self, snapshot_a: str, snapshot_b: str) -> dict[str, Any]:
        """Compare two snapshots.

        Returns dict with keys:
            added_files, removed_files, modified_files, file_diffs
        File_diffs is a dict path -> unified diff string (line-level).
        """
        ...

    async def delete(self, snapshot_id: str) -> bool:
        """Remove a snapshot and its stored content."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# VSSamplerPort — Verbalized Sampling (CodeWhale Phase 6)
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class VSSamplerPort(Protocol):
    """Verbalized sampling interface for pipeline stages.

    Satisfied by: orchestrator.application.verbalized_sampling.VerbalizedSampler

    Decouples ``engine_core.stages.{generate,critique}`` from the concrete
    application implementation, respecting the engine_core↔application
    boundary.
    """

    async def sample(
        self,
        *,
        prompt: str,
        model: Any,
        cfg: Any,
        system_extra: str = "",
        task_type: Any | None = None,
        max_tokens: int = 4096,
        timeout: int = 160,
    ) -> Any:
        """Generate k candidates with verbalized probabilities."""
        ...


class NullSnapshotStore:
    """No-op fallback when snapshot storage is disabled."""

    async def create(
        self, label: str, source_dir: str, metadata: dict[str, Any] | None = None
    ) -> str:
        return ""

    async def restore(self, snapshot_id: str, target_dir: str) -> bool:
        return False

    async def list_snapshots(self) -> list[dict[str, Any]]:
        return []

    async def diff(self, snapshot_a: str, snapshot_b: str) -> dict[str, Any]:
        return {"added_files": [], "removed_files": [], "modified_files": [], "file_diffs": {}}

    async def delete(self, snapshot_id: str) -> bool:
        return False


@runtime_checkable
class FileReaderPort(Protocol):
    """Reads text files from the filesystem.

    Port for the application ingest layer — keeps it pure (no direct
    ``open()`` calls in application code). Satisfied by the stdlib
    ``Path.read_text()`` wrapper in infrastructure.
    """

    async def read_text(self, path: str) -> str:
        """Return the UTF-8 text content at *path* or raise FileNotFoundError."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# NullAdapter — FileReaderPort
# ─────────────────────────────────────────────────────────────────────────────


class NullFileReader:
    """Always raises FileNotFoundError — use in tests where reads are not expected."""

    async def read_text(self, path: str) -> str:
        raise FileNotFoundError(f"NullFileReader: {path} not found")


# ─────────────────────────────────────────────────────────────────────────────
# QualityScorer — Swappable scoring signal for candidate selection
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class QualityScorer(Protocol):
    """Quality signal for ranking candidates.

    Satisfied by: ``services/scorers.py`` adapters (EvaluatorScorer, ProbabilityScorer).

    Enables the VS CandidateSelector to use different quality signals
    (LLM eval, fallback probability) without depending on concrete scorers.
    """

    async def score(self, task: Any, text: str) -> float:
        """Return quality score in [0.0, 1.0]. 1.0 = best."""
        ...


# ─────────────────────────────────────────────────────────────────────────────
# Reranker — Two-stage retrieval reranking
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class Reranker(Protocol):
    """Reranks a list of result dicts using an LLM or cross-encoder.

    Satisfied by: ``infrastructure/reranker.LLMReranker``

    Stage-2 in knowledge recall: takes stage-1 cosine results and refines
    the ordering before returning top_k to the caller.
    """

    async def rerank(
        self,
        query: str,
        results: list[dict[str, Any]],
        top_k: int,
        min_score: float = 0.3,
    ) -> list[dict[str, Any]]:
        """Rerank results and return top_k with updated relevance scores.

        Each dict in ``results`` must have at least ``id`` and ``content`` keys.
        Returns a reordered slice of results with an updated ``relevance_score``
        (float 0.0-1.0) set on each dict.
        """
        ...


# ─────────────────────────────────────────────────────────────────────────────
# Testing ports (Phase 0 — Autonomous Testing Engine)
# ─────────────────────────────────────────────────────────────────────────────


@runtime_checkable
class TestExecutorPort(Protocol):
    """Executes a suite in a workspace.

    Implementations live in infrastructure/test_runners/.
    """

    async def run(
        self,
        workspace: Workspace,
        selection: TestSelection | None = None,
        *,
        timeout_s: float = 120.0,
    ) -> SuiteReport: ...

    def supports(self, framework: str) -> bool: ...


@runtime_checkable
class SandboxPort(Protocol):
    """Provides the isolation boundary a runner executes inside."""

    level: IsolationLevel

    async def exec(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str],
        timeout_s: float,
    ) -> tuple[int, str, str]: ...


@dataclass
class ProjectProbeResult:
    """What happened when a finished project was tried out. None means: not tried."""

    installed: bool | None = None
    migrated: bool | None = None  # also None for a project without migrations
    built: bool | None = None  # also None for a project without a build step
    started: bool | None = None
    tests_ok: bool | None = None
    tests_passed: int = 0
    tests_failed: int = 0
    tests_summary: str = ""
    error: str = ""
    tests_error: str = ""  # only when it is told apart from *error*
    services: dict[str, str] = field(default_factory=dict)
    """Server that the project needs -> "used", "unused", or "missing" during the check."""


@dataclass(frozen=True)
class CommandOutcome:
    """How one command of a generated app ended."""

    code: int
    output: str = ""
    needs_network: bool = False  # it failed because the sandbox has no network


@dataclass
class AppTrial:
    """What happened when an app's own commands were run. None means: not known."""

    installed: bool | None = None
    error: str = ""
    outcomes: list[CommandOutcome] = field(default_factory=list)


@runtime_checkable
class ProjectProbePort(Protocol):
    """Installs, starts and tests a project in isolation, or returns None when it cannot."""

    async def run_commands(
        self, folder: Path, runtime: str, manifest: str, commands: list[str]
    ) -> AppTrial | None: ...

    async def try_out(
        self,
        files: Mapping[str, str],
        requirements: list[str],
        entry: str,
        test_requirements: list[str],
        services: Mapping[str, Mapping[str, str]] | None = None,
    ) -> ProjectProbeResult | None: ...

    async def try_out_site(
        self, files: Mapping[str, str], pages: list[str], others: list[str], has_tests: bool
    ) -> ProjectProbeResult | None: ...

    async def run_page_script(
        self, files: Mapping[str, str], script: str
    ) -> tuple[dict[str, str] | None, str]: ...

    async def try_out_web(
        self, files: Mapping[str, str], pages: list[str], has_tests: bool
    ) -> ProjectProbeResult | None: ...


@runtime_checkable
class MetricCollectorPort(Protocol):
    """Collects code quality metrics from a workspace (Phase 6).

    Implementations live in infrastructure/metrics/. Returns a frozen
    :class:`MetricSnapshot` (pure value object).
    """

    async def collect(self, workspace: Workspace) -> "MetricSnapshot": ...


@runtime_checkable
class BenchmarkPort(Protocol):
    """Runs benchmarks in a workspace (Phase 6)."""

    async def run(
        self,
        workspace: Workspace,
        *,
        timeout_s: float = 300.0,
    ) -> dict[str, float]: ...


# ─────────────────────────────────────────────────────────────────────────────
# Readiness ports (Phase 7, P-1)
# ─────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ProbeContext:
    """Context a probe needs beyond the workspace itself.

    ``sandbox`` is optional and only populated for live probes (P-3), which
    boot the workspace inside the F-3 isolation boundary; static probes
    (P-2) never receive one.
    """

    archetype: "AppArchetype"
    profile: Any = None
    sandbox: "SandboxPort | None" = None


@runtime_checkable
class ProbePort(Protocol):
    """Observes a workspace (or a booted instance of it) and returns evidence.

    Implementations live in infrastructure/readiness_probes/. A probe never
    raises for an ordinary observation failure — it returns an
    INDETERMINATE outcome with the failure captured as evidence.
    """

    requirement_id: str

    async def probe(self, workspace: Workspace, ctx: ProbeContext) -> "RequirementOutcome": ...


@runtime_checkable
class ArtifactEmitterPort(Protocol):
    """Writes production artifacts into a workspace. Idempotent by contract.

    Implementations live in infrastructure/artifact_emitters/ and wrap the
    existing (previously orphan) generators rather than reimplementing them.
    """

    name: str

    def applies_to(self, archetype: "AppArchetype") -> bool: ...

    async def emit(self, workspace: Workspace, profile: Any) -> list[str]: ...
