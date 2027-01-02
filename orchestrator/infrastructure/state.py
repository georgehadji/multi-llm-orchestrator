"""
State Persistence — async SQLite-backed project state for crash recovery
========================================================================
Author: Georgios-Chrysovalantis Chatzivantsidis
Saves full project state after each task completion.
Enables resume from last checkpoint on HALT/crash.

Serialization: JSON (not pickle) — safe for untrusted DB files,
human-readable, and grep-able for debugging.

FIX #10: Migrated from sync sqlite3 to async aiosqlite for consistency
         with cache.py. All public methods are now async.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import socket
import time
from collections.abc import AsyncIterator
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import aiosqlite

from ..budget import Budget
from ..domain.exceptions import PolicyError
from ..models import (
    RESUMABLE_STATUSES,
    AttemptRecord,
    DesignVariant,
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskResult,
    TaskStatus,
    TaskType,
)
from ..policy import EnforcementMode, Policy, PolicySet, RateLimit

logger = logging.getLogger("orchestrator.state")

from .path_provider import CachePathProvider

_DEFAULT_PATHS = CachePathProvider()
DEFAULT_STATE_PATH = _DEFAULT_PATHS.state_db


# ─────────────────────────────────────────────
# JSON serializers / deserializers
# ─────────────────────────────────────────────


def _budget_to_dict(b: Budget) -> dict:
    return {
        "max_usd": b.max_usd,
        "max_time_seconds": b.max_time_seconds,
        "spent_usd": b.spent_usd,
        "start_time": b.start_time,
        # FIX-RESUME-001: Include original_start_time for elapsed time calculation when resuming
        "original_start_time": b.original_start_time,
        # Active run time so far. Wall-clock starts alone count the idle gap
        # before a resume as spent time.
        "elapsed_seconds": b.elapsed_seconds,
        "phase_spent": b.phase_spent,
    }


def _budget_from_dict(d: dict) -> Budget:
    b = Budget(
        max_usd=d["max_usd"],
        max_time_seconds=d["max_time_seconds"],
        spent_usd=d["spent_usd"],
        start_time=d["start_time"],
    )
    # Shift the start so elapsed_seconds resumes from the saved active time. Older
    # saves lack it and get a fresh clock: the project's age would use up any limit.
    b.original_start_time = time.time() - d.get("elapsed_seconds", 0.0)
    b.phase_spent = d.get("phase_spent", b.phase_spent)
    return b


def _enum_or_none(kind: type[Enum], value: str | None) -> Any:
    """Return the member of *kind*, or None for a value that no longer exists."""
    try:
        return kind(value)
    except ValueError:
        return None


def _task_to_dict(t: Task) -> dict:
    """Serialize Task to dict - includes all App Builder fields (BUG-001 FIX)."""
    return {
        "id": t.id,
        "type": t.type.value,
        "prompt": t.prompt,
        "context": t.context,
        "dependencies": t.dependencies,
        "acceptance_threshold": t.acceptance_threshold,
        "max_iterations": t.max_iterations,
        "max_output_tokens": t.max_output_tokens,
        "status": t.status.value,
        "hard_validators": t.hard_validators,
        # BUG-001 FIX: Added missing App Builder fields
        "target_path": t.target_path,
        "module_name": t.module_name,
        "tech_context": t.tech_context,
        "target_language": t.target_language,
        "revision_context": t.revision_context,
        "mode": t.mode,
        "preferred_model": getattr(t.preferred_model, "value", t.preferred_model),
        "design_variant": getattr(t.design_variant, "value", t.design_variant),
    }


def _task_from_dict(d: dict) -> Task:
    """Deserialize dict to Task - restores App Builder fields (BUG-001 FIX)."""
    t = Task(
        id=d["id"],
        type=TaskType(d["type"]),
        prompt=d["prompt"],
        context=d.get("context", ""),
        dependencies=d.get("dependencies", []),
        hard_validators=d.get("hard_validators", []),
        # BUG-001 FIX: Restore App Builder fields with defaults for backward compat
        target_path=d.get("target_path", ""),
        module_name=d.get("module_name", ""),
        tech_context=d.get("tech_context", ""),
        target_language=d.get("target_language", ""),
        revision_context=d.get("revision_context", ""),
        mode=d.get("mode", ""),
        preferred_model=_enum_or_none(Model, d.get("preferred_model")),
        design_variant=_enum_or_none(DesignVariant, d.get("design_variant")),
    )
    # Use .get() with defaults for backward compatibility
    t.acceptance_threshold = d.get("acceptance_threshold", 0.85)
    t.max_iterations = d.get("max_iterations", 3)
    t.max_output_tokens = d.get("max_output_tokens", 4096)
    t.status = TaskStatus(d.get("status", "pending"))
    return t


def _attempt_to_dict(a) -> dict:
    """Convert an attempt record to a dict. Accepts both AttemptRecord and dict."""
    if hasattr(a, "attempt_num"):
        return {
            "attempt_num": a.attempt_num,
            "model_used": a.model_used,
            "output_snippet": a.output_snippet,
            "failure_reason": a.failure_reason,
            "validators_failed": getattr(a, "validators_failed", []),
            "score": getattr(a, "score", 0.0),
        }
    # Fallback for raw dict
    return {
        "attempt_num": a.get("attempt_num", a.get("attempt", 0)) if isinstance(a, dict) else 0,
        "model_used": a.get("model_used", "") if isinstance(a, dict) else "",
        "output_snippet": a.get("output_snippet", "") if isinstance(a, dict) else "",
        "failure_reason": a.get("failure_reason", "") if isinstance(a, dict) else "",
        "validators_failed": a.get("validators_failed", []) if isinstance(a, dict) else [],
        "score": a.get("score", 0.0) if isinstance(a, dict) else 0.0,
    }


def _attempt_from_dict(d: dict) -> AttemptRecord:
    return AttemptRecord(
        attempt_num=d.get("attempt_num", 1),
        model_used=d.get("model_used", ""),
        output_snippet=d.get("output_snippet", ""),
        failure_reason=d.get("failure_reason", ""),
        validators_failed=d.get("validators_failed", []),
        score=d.get("score", 0.0),
    )


def _result_to_dict(r: TaskResult) -> dict:
    return {
        "task_id": r.task_id,
        "task_type": r.task_type if hasattr(r, "task_type") else "",
        "output": r.output,
        "score": r.score,
        "model_used": r.model_used.value,
        "reviewer_model": r.reviewer_model.value if r.reviewer_model else None,
        "tokens_used": r.tokens_used,
        "iterations": r.iterations,
        "cost_usd": r.cost_usd,
        "status": r.status.value,
        "critique": r.critique,
        "deterministic_check_passed": r.deterministic_check_passed,
        "degraded_fallback_count": r.degraded_fallback_count,
        "attempt_history": [_attempt_to_dict(a) for a in r.attempt_history],
        "stop_reason": r.metadata.get("stop_reason", ""),
        "claim_check": r.metadata.get("claim_check"),
        "requirement_checks": r.metadata.get("requirement_checks"),
    }


def _result_from_dict(d: dict) -> TaskResult:
    reviewer = d.get("reviewer_model")

    # Handle unknown models (e.g., removed models like kimi-k2.5)
    def _safe_model(model_value: str) -> Model:
        try:
            return Model(model_value)
        except ValueError:
            logger.warning(
                "Unknown model '%s' in persisted state — falling back to %s. "
                "This may indicate stale data or a model removed from the registry.",
                model_value,
                Model.GPT_4O_MINI.value,
            )
            return Model.GPT_4O_MINI

    return TaskResult(
        task_id=d["task_id"],
        task_type=d.get("task_type", ""),
        output=d["output"],
        score=d["score"],
        model_used=_safe_model(d["model_used"]),
        reviewer_model=_safe_model(reviewer) if reviewer else None,
        tokens_used=d.get("tokens_used", {"input": 0, "output": 0}),
        iterations=d.get("iterations", 0),
        cost_usd=d.get("cost_usd", 0.0),
        status=TaskStatus(d.get("status", "completed")),
        critique=d.get("critique", ""),
        deterministic_check_passed=d.get("deterministic_check_passed", True),
        degraded_fallback_count=d.get("degraded_fallback_count", 0),
        attempt_history=[_attempt_from_dict(a) for a in d.get("attempt_history", [])],
        metadata={
            key: d[key]
            for key in ("stop_reason", "claim_check", "requirement_checks")
            if d.get(key)
        },
    )


def _policy_to_dict(p: Policy) -> dict:
    d = dataclasses.asdict(p)
    if p.blocked_models is not None:
        d["blocked_models"] = [m.value for m in p.blocked_models]  # Model is not a str enum
    return d


def _policies_to_dict(policies: PolicySet | None) -> dict | None:
    if policies is None:
        return None
    return {
        "global_policies": [_policy_to_dict(p) for p in policies.global_policies],
        "node_policies": {
            tid: [_policy_to_dict(p) for p in ps] for tid, ps in policies.node_policies.items()
        },
    }


def _policy_from_dict(d: dict) -> Policy:
    policy = Policy(**d)
    if policy.blocked_models is not None:
        policy.blocked_models = [Model(m) for m in policy.blocked_models]
    if policy.enforcement_mode is not None:
        policy.enforcement_mode = EnforcementMode(policy.enforcement_mode)
    if policy.rate_limit is not None:
        policy.rate_limit = RateLimit(**d["rate_limit"])
    return policy


def _policies_from_dict(d: dict | None) -> PolicySet | None:
    """Rebuild the saved rules, or raise: a project must not resume without them."""
    if d is None:
        return None
    try:
        return PolicySet(
            global_policies=[_policy_from_dict(p) for p in d["global_policies"]],
            node_policies={
                tid: [_policy_from_dict(p) for p in policies]
                for tid, policies in d["node_policies"].items()
            },
        )
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise PolicyError(f"Cannot read the saved policies of this project: {exc}") from exc


def _state_to_dict(state: ProjectState) -> dict:
    return {
        "project_description": state.project_description,
        "success_criteria": state.success_criteria,
        "budget": _budget_to_dict(state.budget),
        "tasks": {tid: _task_to_dict(t) for tid, t in state.tasks.items()},
        "results": {tid: _result_to_dict(r) for tid, r in state.results.items()},
        "api_health": state.api_health,
        "status": state.status.value,
        "execution_order": state.execution_order,
        "policies": _policies_to_dict(state.policies),
    }


def _state_from_dict(d: dict) -> ProjectState:
    return ProjectState(
        project_description=d["project_description"],
        success_criteria=d["success_criteria"],
        budget=_budget_from_dict(d["budget"]),
        tasks={tid: _task_from_dict(t) for tid, t in d.get("tasks", {}).items()},
        results={tid: _result_from_dict(r) for tid, r in d.get("results", {}).items()},
        api_health=d.get("api_health", {}),
        status=ProjectStatus(d.get("status", "PARTIAL_SUCCESS")),
        execution_order=d.get("execution_order", []),
        policies=_policies_from_dict(d.get("policies")),
    )


# ─────────────────────────────────────────────
# StateManager (async)
# ─────────────────────────────────────────────


class StateManager:
    """
    FIX #10: Async aiosqlite-backed state manager.
    Persistent connection with one-time schema init.
    """

    # Connection timeout in seconds (prevents infinite hangs)
    _CONN_TIMEOUT: float = 10.0
    # A project lock lapses this long after its last heartbeat.
    _LOCK_TTL: float = 30.0

    def __init__(self, db_path: Path = DEFAULT_STATE_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_path = str(db_path)
        self._conn: Optional[aiosqlite.Connection] = None
        self._lock: Optional[asyncio.Lock] = None  # lazy — created inside event loop

    async def _get_conn(self) -> aiosqlite.Connection:
        """
        Get or create persistent connection with proper error handling.

        BUG-DBCONN-001 FIX: Connection initialization is protected with
        try/except to ensure proper cleanup on error.

        FIX STATE-001: Added timeout to prevent infinite hangs on DB init.
        """
        if self._lock is None:
            self._lock = asyncio.Lock()
        if self._conn is None:
            async with self._lock:
                if self._conn is None:
                    # Use a local `conn` during the entire init sequence.
                    # self._conn is intentionally kept None until *after* the
                    # migration completes so that a concurrent caller whose outer
                    # `if self._conn is None` check races ahead sees None, enters
                    # the lock, and blocks — instead of receiving a half-ready
                    # connection that is missing the migration columns.
                    conn = None
                    try:
                        # FIX STATE-001: Timeout prevents infinite hang
                        conn = await asyncio.wait_for(
                            aiosqlite.connect(self._db_path), timeout=self._CONN_TIMEOUT
                        )
                        # WAL mode for better concurrency
                        await conn.execute("PRAGMA journal_mode=WAL")
                        # CRITICAL FIX: synchronous=FULL for durability on power failure
                        # This ensures data is written to disk before commit returns
                        await conn.execute("PRAGMA synchronous=FULL")
                        # Additional durability settings
                        await conn.execute(
                            "PRAGMA wal_autocheckpoint=0"
                        )  # Manual checkpoint control
                        await conn.executescript("""
                            CREATE TABLE IF NOT EXISTS projects (
                                project_id TEXT PRIMARY KEY,
                                state      TEXT NOT NULL,
                                status     TEXT NOT NULL,
                                created_at REAL NOT NULL,
                                updated_at REAL NOT NULL
                            );
                            CREATE TABLE IF NOT EXISTS checkpoints (
                                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                                project_id TEXT NOT NULL,
                                task_id    TEXT NOT NULL,
                                state      TEXT NOT NULL,
                                created_at REAL NOT NULL,
                                FOREIGN KEY (project_id) REFERENCES projects(project_id)
                            );
                            CREATE TABLE IF NOT EXISTS project_locks (
                                project_id TEXT PRIMARY KEY,
                                locked_at  REAL NOT NULL,
                                locked_by  TEXT NOT NULL
                            );
                            CREATE TABLE IF NOT EXISTS circuit_breaker_state (
                                model_name    TEXT PRIMARY KEY,
                                failure_count INTEGER NOT NULL DEFAULT 0,
                                updated_at    REAL NOT NULL
                            );
                        """)
                        await conn.commit()
                        # BUG-NEW-003 FIX: Run migration inline using the same async
                        # connection instead of opening a second sync connection.
                        # This avoids "database is locked" errors from competing
                        # sqlite3 handles on the same WAL-mode database.
                        for col in ("project_description", "keywords_json"):
                            try:
                                await conn.execute(f"ALTER TABLE projects ADD COLUMN {col} TEXT")
                            except aiosqlite.OperationalError:
                                pass  # column already exists
                        await conn.commit()
                        # Migration complete — only now expose the connection.
                        self._conn = conn
                    except asyncio.CancelledError:
                        # CancelledError is not an Exception, so none of the handlers below see
                        # it. Without this the half-initialised connection keeps its non-daemon
                        # worker thread, and the interpreter cannot exit. stop() is synchronous,
                        # so a second cancellation cannot interrupt the cleanup.
                        if conn is not None:
                            conn.stop()
                        raise
                    except asyncio.TimeoutError:
                        logger.error("State DB connection timed out after %ds", self._CONN_TIMEOUT)
                        if conn is not None:
                            try:
                                await conn.close()
                            except Exception:
                                pass
                        raise
                    except aiosqlite.Error as e:
                        logger.error("Failed to initialize state connection: %s", e)
                        if conn is not None:
                            try:
                                await conn.close()
                            except Exception:
                                pass
                        raise
                    except Exception as e:
                        logger.error("Unexpected error during state init: %s", e)
                        if conn is not None:
                            try:
                                await conn.close()
                            except Exception:
                                pass
                        raise
        return self._conn

    async def save_project(self, project_id: str, state: ProjectState):
        now = time.time()
        blob = json.dumps(_state_to_dict(state))

        # Extract and store resume metadata for auto-resume detection
        keywords_json = extract_and_store_keywords(state.project_description)

        db = await self._get_conn()
        await db.execute(
            """INSERT OR REPLACE INTO projects
               (project_id, state, status, created_at, updated_at, project_description, keywords_json)
               VALUES (?, ?, ?, COALESCE(
                   (SELECT created_at FROM projects WHERE project_id = ?), ?
               ), ?, ?, ?)""",
            (
                project_id,
                blob,
                state.status.value,
                project_id,
                now,
                now,
                state.project_description,
                keywords_json,
            ),
        )
        await db.commit()
        # CRITICAL FIX: Checkpoint WAL after project save for durability
        await self._checkpoint_wal()

    async def save_checkpoint(self, project_id: str, task_id: str, state: ProjectState):
        blob = json.dumps(_state_to_dict(state))
        db = await self._get_conn()
        await db.execute("BEGIN")
        try:
            await db.execute(
                "INSERT INTO checkpoints (project_id, task_id, state, created_at) "
                "VALUES (?, ?, ?, ?)",
                (project_id, task_id, blob, time.time()),
            )
            # Retain only the 10 most recent checkpoints per project to prevent
            # unbounded table growth.
            await db.execute(
                """
                DELETE FROM checkpoints
                WHERE project_id = ?
                  AND id NOT IN (
                      SELECT id FROM checkpoints
                      WHERE project_id = ?
                      ORDER BY created_at DESC
                      LIMIT 10
                  )
                """,
                (project_id, project_id),
            )
            await db.commit()
        except Exception:
            try:
                await db.rollback()
            except Exception:
                pass
            raise
        # CRITICAL FIX: Checkpoint WAL to main database after critical writes
        # This ensures data survives power failure
        await self._checkpoint_wal()
        logger.info(f"Checkpoint saved: project={project_id}, task={task_id}")

    async def _checkpoint_wal(self):
        """Checkpoint WAL to main database file for durability."""
        try:
            db = await self._get_conn()
            await db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        except Exception as e:
            logger.warning(f"WAL checkpoint failed: {e}")

    async def load_project(self, project_id: str) -> Optional[ProjectState]:
        db = await self._get_conn()
        async with db.execute(
            "SELECT state FROM projects WHERE project_id = ?", (project_id,)
        ) as cursor:
            row = await cursor.fetchone()
        if row:
            return self._deserialize_state(row[0], context=f"project={project_id}")
        return None

    async def load_latest_checkpoint(self, project_id: str) -> Optional[ProjectState]:
        db = await self._get_conn()
        async with db.execute(
            """SELECT state FROM checkpoints
               WHERE project_id = ? ORDER BY created_at DESC LIMIT 1""",
            (project_id,),
        ) as cursor:
            row = await cursor.fetchone()
        if row:
            return self._deserialize_state(row[0], context=f"checkpoint project={project_id}")
        return None

    async def save_circuit_breaker_state(self, model_name: str, failure_count: int) -> None:
        """Persist circuit breaker failure count for a model across restarts."""
        db = await self._get_conn()
        await db.execute(
            """INSERT OR REPLACE INTO circuit_breaker_state (model_name, failure_count, updated_at)
               VALUES (?, ?, ?)""",
            (model_name, failure_count, time.time()),
        )
        await db.commit()

    async def load_circuit_breaker_state(
        self, max_age_seconds: float | None = None
    ) -> dict[str, int]:
        """Load persisted circuit breaker failure counts.

        Args:
            max_age_seconds: Skip rows last updated longer ago than this.
                None loads every row.

        Returns:
            Mapping of model_name → failure_count.
        """
        cutoff = 0.0 if max_age_seconds is None else time.time() - max_age_seconds
        db = await self._get_conn()
        async with db.execute(
            "SELECT model_name, failure_count FROM circuit_breaker_state WHERE updated_at >= ?",
            (cutoff,),
        ) as cursor:
            rows = await cursor.fetchall()
        return {row[0]: row[1] for row in rows}

    def _deserialize_state(self, blob: str, context: str = "") -> Optional[ProjectState]:
        """
        Safely deserialize a persisted ProjectState blob.

        Returns None (and logs a warning) instead of raising on corrupt data,
        so callers can skip a damaged resume rather than crashing. Unreadable
        policies do raise PolicyError: None would restart the project without them.
        """
        try:
            data = json.loads(blob)
        except (json.JSONDecodeError, ValueError) as exc:
            logger.warning("Corrupt JSON in state store (%s): %s — skipping resume", context, exc)
            return None
        try:
            return _state_from_dict(data)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning(
                "Schema mismatch in persisted state (%s): %s — skipping resume", context, exc
            )
            return None

    async def list_projects(self) -> list[dict]:
        db = await self._get_conn()
        async with db.execute(
            "SELECT project_id, status, created_at, updated_at "
            "FROM projects ORDER BY updated_at DESC"
        ) as cursor:
            rows = await cursor.fetchall()
        return [
            {"project_id": r[0], "status": r[1], "created_at": r[2], "updated_at": r[3]}
            for r in rows
        ]

    async def delete_project(self, project_id: str):
        db = await self._get_conn()
        await db.execute("DELETE FROM checkpoints WHERE project_id = ?", (project_id,))
        await db.execute("DELETE FROM projects WHERE project_id = ?", (project_id,))
        await db.commit()

    async def find_resumable(self, keywords: list[str]) -> list[dict]:
        """Find projects with matching keywords that are resumable.

        Returns list of dicts with: project_id, description, keywords, status, updated_at
        Only returns projects whose status is in RESUMABLE_STATUSES.
        ``updated_at`` is a Unix timestamp float from the DB.
        """
        db = await self._get_conn()

        # Match any of the provided keywords with a text search in keywords_json;
        # no keywords returns every resumable project. Only "?" placeholders are
        # interpolated into the SQL, never values.
        statuses = sorted(s.value for s in RESUMABLE_STATUSES)
        params: list[str] = list(statuses)
        keyword_clause = ""
        if keywords:
            keyword_clause = "AND (" + " OR ".join(["keywords_json LIKE ?"] * len(keywords)) + ")"
            params += [f'%"{kw}"%' for kw in keywords]

        query = f"""SELECT project_id, project_description, keywords_json, status, updated_at
                   FROM projects
                   WHERE status IN ({", ".join("?" * len(statuses))})
                   AND keywords_json IS NOT NULL
                   {keyword_clause}
                   ORDER BY updated_at DESC
                   LIMIT 50"""
        async with db.execute(query, params) as cursor:
            rows = await cursor.fetchall()

        result = []
        for row in rows:
            project_id, desc, kw_json, status, updated_at = row
            try:
                keywords_list = json.loads(kw_json) if kw_json else []
            except json.JSONDecodeError:
                keywords_list = []
            result.append(
                {
                    "project_id": project_id,
                    "description": desc or "",
                    "keywords": keywords_list,
                    "status": status,
                    "updated_at": updated_at or 0.0,
                }
            )
        return result

    async def _has_resume_columns(self) -> bool:
        """Check if resume columns exist in projects table.

        Returns:
            True if project_description and keywords_json columns exist
        """
        db = await self._get_conn()
        async with db.execute("PRAGMA table_info(projects)") as cursor:
            rows = await cursor.fetchall()
            columns = {row[1] for row in rows}
            return "project_description" in columns and "keywords_json" in columns

    async def close(self) -> None:
        """Close the aiosqlite connection gracefully before the event loop shuts down."""
        if self._conn is not None:
            try:
                await self._conn.close()
                await asyncio.sleep(0)
            except Exception:
                pass
            finally:
                # Always drop the handle, so the next _get_conn() reconnects.
                self._conn = None

    async def acquire_project_lock(self, project_id: str) -> bool:
        """Acquire advisory lock for *project_id*; it expires _LOCK_TTL after its last refresh.

        Wall-clock time, because the row outlives the process and the boot:
        a time.monotonic() stamp from before a reboot looked fresh for hours.
        Returns True if acquired, False if held by another instance.
        """
        conn = await self._get_conn()
        try:
            await conn.execute(
                "DELETE FROM project_locks WHERE locked_at < ?",
                (time.time() - self._LOCK_TTL,),
            )
            await conn.execute(
                "INSERT INTO project_locks (project_id, locked_at, locked_by) VALUES (?, ?, ?)",
                (project_id, time.time(), os.getpid()),
            )
            await conn.commit()
            return True
        except aiosqlite.IntegrityError:
            await conn.rollback()
            return False
        except Exception:
            await conn.rollback()
            return False

    async def release_project_lock(self, project_id: str) -> None:
        """Release a previously acquired advisory lock."""
        conn = await self._get_conn()
        try:
            await conn.execute("DELETE FROM project_locks WHERE project_id = ?", (project_id,))
            await conn.commit()
        except Exception:
            await conn.rollback()

    async def _lock_db_execute(self, sql: str, params: tuple) -> None:
        """Run one lock statement on its own short-lived connection.

        The lease outlives the run, and a run closes the shared connection at
        its end (project_runner), so the heartbeat and release must not depend on it.
        """
        async with aiosqlite.connect(self._db_path, timeout=self._CONN_TIMEOUT) as db:
            await db.execute(sql, params)
            await db.commit()

    @contextlib.asynccontextmanager
    async def project_lease(self, project_id: str) -> AsyncIterator[bool]:
        """Hold the project lock for the whole block, released on any exit.

        Yields False (and holds nothing) when another instance has the lock.
        A heartbeat refreshes the row every _LOCK_TTL / 3, so a run longer
        than the TTL keeps its lock; a crashed run's lock lapses after the TTL.
        """
        if not await self.acquire_project_lock(project_id):
            yield False
            return

        async def heartbeat() -> None:
            while True:
                await asyncio.sleep(self._LOCK_TTL / 3)
                try:
                    await self._lock_db_execute(
                        "UPDATE project_locks SET locked_at = ? WHERE project_id = ? AND locked_by = ?",
                        (time.time(), project_id, os.getpid()),
                    )
                except Exception as exc:
                    logger.warning("Project lock refresh failed for %s: %s", project_id, exc)

        beat = asyncio.create_task(heartbeat())
        try:
            yield True
        finally:
            beat.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await beat
            try:
                await self._lock_db_execute(
                    "DELETE FROM project_locks WHERE project_id = ?", (project_id,)
                )
            except Exception as exc:
                logger.warning("Failed to release project lock for %s: %s", project_id, exc)


# ─────────────────────────────────────────────
# Migration functions (Task 2: Database Persistence)
# ─────────────────────────────────────────────


def migrate_add_resume_fields(db_path: str | Path) -> bool:
    """
    Add project_description and keywords_json columns to projects table.

    Parameters:
    -----------
    db_path : str | Path
        Path to the SQLite database file

    Returns:
    --------
    bool
        True if migration succeeded, False otherwise

    Notes:
    ------
    - Idempotent: safe to call multiple times (checks if columns exist)
    - Handles empty databases gracefully
    - Existing projects get NULL for new columns
    """
    import sqlite3

    db_path = Path(db_path) if isinstance(db_path, str) else db_path
    conn = None
    try:
        conn = sqlite3.connect(str(db_path))
        cursor = conn.cursor()

        # Check if project_description column exists
        cursor.execute("PRAGMA table_info(projects)")
        columns = {row[1] for row in cursor.fetchall()}

        # Add project_description if it doesn't exist
        if "project_description" not in columns:
            cursor.execute("ALTER TABLE projects ADD COLUMN project_description TEXT")

        # Add keywords_json if it doesn't exist
        if "keywords_json" not in columns:
            cursor.execute("ALTER TABLE projects ADD COLUMN keywords_json TEXT")

        conn.commit()
        return True

    except Exception as e:
        logger.error(f"Migration failed: {e}")
        return False
    finally:
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass


def extract_and_store_keywords(description: str | None) -> str | None:
    """
    Extract keywords from description and return as JSON string.

    Parameters:
    -----------
    description : str | None
        Project description to extract keywords from

    Returns:
    --------
    str | None
        JSON array string (e.g., '["api", "rest"]') or None if description is None/empty
    """
    if not description:
        return None

    from ..state_mgmt.resume_detector import _extract_keywords

    keywords = _extract_keywords(description)

    if not keywords:
        return None

    return json.dumps(sorted(keywords))
