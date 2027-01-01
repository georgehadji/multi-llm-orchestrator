"""
Session Manager - Manages IDE session state
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from orchestrator.safety.secure_execution import PathTraversalError, SecurePath

from .log_config import get_logger

logger = get_logger(__name__)


class SessionMode(str, Enum):
    """Session operation modes."""

    BUILD = "build"
    PLAN = "plan"
    CHAT = "chat"
    DEBUG = "debug"


class AutonomyLevel(str, Enum):
    """Autonomy levels for code generation."""

    LITE = "lite"
    STANDARD = "standard"
    AUTONOMOUS = "autonomous"
    MAX = "max"


class SessionSettings(BaseModel):
    """What a client may set on a session, over REST and over the WebSocket."""

    mode: SessionMode = SessionMode.BUILD
    autonomy: AutonomyLevel = AutonomyLevel.STANDARD
    budget: float = Field(default=5.0, ge=0, allow_inf_nan=False)
    model: str = "auto"

    @field_validator("mode", "autonomy", mode="before")
    @classmethod
    def _ignore_case(cls, value: Any) -> Any:
        return value.lower() if isinstance(value, str) else value


@dataclass
class FileNode:
    """File tree node."""

    name: str
    type: str  # "file" or "folder"
    children: list[FileNode] = field(default_factory=list)
    content: str | None = None
    language: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = {"name": self.name, "type": self.type}
        if self.type == "folder" and self.children:
            result["children"] = [c.to_dict() for c in self.children]
        if self.type == "file":
            result["language"] = self.language or "text"
        return result


@dataclass
class ChatMessage:
    """Chat message in session."""

    role: str  # "user" or "assistant"
    content: str | None
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M"))
    thinking: bool = False
    steps: list[dict[str, Any]] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    cost: float | None = None
    quality: float | None = None
    id: str = field(default_factory=lambda: uuid.uuid4().hex)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskProgress:
    """Task progress tracking."""

    task_id: str
    name: str
    status: str = "pending"  # pending, running, completed, failed
    model: str | None = None
    score: float | None = None
    cost: float = 0.0
    elapsed: float = 0.0
    repairs: int = 0


@dataclass
class SessionState:
    """Complete session state."""

    id: str
    #: Principal that created this session. Every session-scoped route checks
    #: it before acting (T7). Empty only for sessions predating ownership.
    owner_id: str = ""
    project_name: str = "Untitled Project"
    description: str = ""
    mode: SessionMode = SessionMode.BUILD
    autonomy: AutonomyLevel = AutonomyLevel.STANDARD
    model: str = "auto"
    budget: float = 5.0
    spent: float = 0.0
    created_at: float = field(default_factory=lambda: datetime.now().timestamp())
    started_at: float | None = None
    messages: list[ChatMessage] = field(default_factory=list)
    files: list[FileNode] = field(default_factory=list)
    tasks: list[TaskProgress] = field(default_factory=list)
    terminal_lines: list[dict[str, str]] = field(default_factory=list)
    quality_score: float = 0.0
    cache_hit_rate: float = 0.0
    status: str = "idle"  # idle, running, paused, completed, error

    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary for API responses."""
        elapsed = (datetime.now().timestamp() - self.started_at) if self.started_at else 0
        completed_tasks = sum(1 for t in self.tasks if t.status == "completed")
        total_tasks = len(self.tasks) if self.tasks else 1

        return {
            "id": self.id,
            "owner_id": self.owner_id,
            "created_at": self.created_at,
            "project": {
                "name": self.project_name,
                "description": self.description,
            },
            "settings": {
                "mode": self.mode.value,
                "autonomy": self.autonomy.value,
                "model": self.model,
            },
            "budget": {
                "total": round(self.budget, 2),
                "spent": round(self.spent, 2),
                "remaining": round(self.budget - self.spent, 2),
                "percent": round(self.spent / self.budget * 100, 1) if self.budget > 0 else 0,
            },
            "progress": {
                "total_tasks": total_tasks,
                "completed_tasks": completed_tasks,
                "percent": round(completed_tasks / total_tasks * 100, 1) if total_tasks > 0 else 0,
            },
            "time": {
                "elapsed": self._format_time(elapsed),
                "elapsed_seconds": elapsed,
            },
            "metrics": {
                "quality_score": round(self.quality_score, 2),
                "cache_hit_rate": round(self.cache_hit_rate, 2),
            },
            "status": self.status,
            "messages": [m.to_dict() for m in self.messages[-50:]],  # Last 50 messages
            "files": [f.to_dict() for f in self.files],
            "tasks": [asdict(t) for t in self.tasks],
            "terminal_lines": self.terminal_lines[-100:],  # Last 100 lines
        }

    @staticmethod
    def _format_time(seconds: float) -> str:
        if seconds < 60:
            return f"{int(seconds)}s"
        elif seconds < 3600:
            return f"{int(seconds/60)}m {int(seconds%60)}s"
        else:
            return f"{int(seconds/3600)}h {int((seconds%3600)/60)}m"


class SessionManager:
    """Manages all IDE sessions."""

    def __init__(self, storage_path: Path | None = None):
        self._sessions: dict[str, SessionState] = {}
        self._storage_path = storage_path or Path.home() / ".orchestrator" / "ide_sessions"
        self._storage_path.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()
        logger.info(f"SessionManager initialized, storage: {self._storage_path}")

    async def create_session(
        self,
        project_name: str = "Untitled Project",
        description: str = "",
        mode: str = "build",
        autonomy: str = "standard",
        budget: float = 5.0,
        model: str = "auto",
        owner_id: str = "",
    ) -> SessionState:
        """Create a new session owned by `owner_id`."""
        # The whole UUID. This used to be str(uuid.uuid4())[:8] — 32 bits,
        # which is enumerable, and session IDs were the only thing standing
        # between a caller and someone else's project (T7).
        session_id = str(uuid.uuid4())
        session = SessionState(
            id=session_id,
            owner_id=owner_id,
            project_name=project_name,
            description=description,
            mode=SessionMode(mode.lower()),
            autonomy=AutonomyLevel(autonomy.lower()),
            budget=budget,
            model=model,
            started_at=datetime.now().timestamp(),
        )

        async with self._lock:
            self._sessions[session_id] = session

        # Persist session
        await self._save_session(session)

        logger.info(f"Session created: {session_id}, project={project_name}")
        return session

    async def get_session(self, session_id: str) -> SessionState | None:
        """Get session by ID, loading it from disk after a restart."""
        async with self._lock:
            session = self._sessions.get(session_id)
        if session is None:
            # Outside the lock: load_session caches the result under the same lock.
            session = await self.load_session(session_id)
        return session

    async def update_session(self, session_id: str, **updates) -> SessionState | None:
        """Update session fields. An unknown mode or autonomy raises ValueError."""
        if "mode" in updates:
            updates["mode"] = SessionMode(updates["mode"].lower())
        if "autonomy" in updates:
            updates["autonomy"] = AutonomyLevel(updates["autonomy"].lower())

        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return None

            for key, value in updates.items():
                if hasattr(session, key):
                    setattr(session, key, value)

            await self._save_session(session)
            return session

    async def add_message(self, session_id: str, message: ChatMessage) -> bool:
        """Add chat message to session."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False
            session.messages.append(message)
            await self._save_session(session)
            return True

    async def replace_message(self, session_id: str, message_id: str, message: ChatMessage) -> bool:
        """Put `message` in the place of the one with `message_id`."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False
            for index, old in enumerate(session.messages):
                if old.id == message_id:
                    session.messages[index] = message
                    await self._save_session(session)
                    return True
            return False

    async def add_file(self, session_id: str, file_node: FileNode) -> bool:
        """Add file to session file tree."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False
            session.files.append(file_node)
            await self._save_session(session)
            return True

    async def update_file(self, session_id: str, path: str, content: str) -> bool:
        """Update file content."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            # Find and update file
            def update_in_tree(nodes: list[FileNode], parts: list[str], depth: int = 0) -> bool:
                for node in nodes:
                    if node.name == parts[depth]:
                        if depth == len(parts) - 1:
                            node.content = content
                            return True
                        if node.type == "folder":
                            return update_in_tree(node.children, parts, depth + 1)
                return False

            path_parts = path.split("/")
            if not update_in_tree(session.files, path_parts):
                return False
            await self._save_session(session)
            return True

    async def add_task(self, session_id: str, task: TaskProgress) -> bool:
        """Add task to session."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False
            session.tasks.append(task)
            await self._save_session(session)
            return True

    async def update_task(self, session_id: str, task_id: str, **updates) -> bool:
        """Update task progress."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if not session:
                return False

            for task in session.tasks:
                if task.task_id == task_id:
                    for key, value in updates.items():
                        if hasattr(task, key):
                            setattr(task, key, value)
                    await self._save_session(session)
                    return True
            return False

    async def add_terminal_line(self, session_id: str, line_type: str, text: str):
        """Add terminal output line."""
        async with self._lock:
            session = self._sessions.get(session_id)
            if session:
                session.terminal_lines.append({"type": line_type, "text": text})
                # Keep only last 200 lines
                if len(session.terminal_lines) > 200:
                    session.terminal_lines = session.terminal_lines[-200:]
                await self._save_session(session)

    async def list_sessions(self, owner_id: str | None = None) -> list[dict[str, Any]]:
        """List sessions, optionally only those owned by `owner_id`.

        Callers that pass None get everything, so ownership filtering is the
        route's decision, not a silent default that hides sessions from an
        admin tool.
        """
        async with self._lock:
            return [
                {
                    "id": s.id,
                    "owner_id": s.owner_id,
                    "project_name": s.project_name,
                    "status": s.status,
                    "created_at": s.created_at,
                }
                for s in self._sessions.values()
                if owner_id is None or s.owner_id == owner_id
            ]

    async def delete_session(self, session_id: str) -> bool:
        """Delete a session."""
        async with self._lock:
            if session_id in self._sessions:
                del self._sessions[session_id]
                # Remove persisted file
                try:
                    session_file = self._session_file(session_id)
                except PathTraversalError:
                    logger.warning("Refused to unlink an out-of-root session file")
                    return True
                if session_file.exists():
                    session_file.unlink()
                logger.info(f"Session deleted: {session_id}")
                return True
            return False

    def _session_file(self, session_id: str) -> Path:
        """The on-disk path for `session_id`, guaranteed inside the store.

        `session_id` reaches this from the network, and
        ``storage_path / f"{session_id}.json"`` happily accepts ``../..`` —
        the same containment failure as SEC-005, in a second place.
        """
        return SecurePath(self._storage_path, f"{session_id}.json").resolved

    async def _save_session(self, session: SessionState):
        """Persist session to disk."""
        try:
            session_file = self._session_file(session.id)
            # Write a temp file and swap it in, so a crash mid-write never
            # truncates the last good copy.
            tmp = session_file.with_suffix(".json.tmp")
            with open(tmp, "w") as f:
                json.dump(session.to_dict(), f, indent=2)
            os.replace(tmp, session_file)
        except PathTraversalError:
            logger.warning("Refused to save a session with an out-of-root id")
        except Exception as e:
            logger.error(f"Failed to save session {session.id}: {e}")

    async def load_session(self, session_id: str) -> SessionState | None:
        """Load session from disk."""
        try:
            session_file = self._session_file(session_id)
        except PathTraversalError:
            logger.warning("Refused to load a session with an out-of-root id")
            return None
        if not session_file.exists():
            return None

        try:
            with open(session_file) as f:
                data = json.load(f)

            # Reconstruct session from dict
            session = SessionState(
                id=data["id"],
                owner_id=data.get("owner_id", ""),
                project_name=data["project"]["name"],
                description=data["project"]["description"],
                mode=SessionMode(data["settings"]["mode"]),
                autonomy=AutonomyLevel(data["settings"]["autonomy"]),
                model=data["settings"]["model"],
                # Files from before this field existed say when they were last saved.
                created_at=data.get("created_at") or session_file.stat().st_mtime,
                budget=data["budget"]["total"],
                spent=data["budget"]["spent"],
                quality_score=data["metrics"]["quality_score"],
                cache_hit_rate=data["metrics"]["cache_hit_rate"],
                status=data["status"],
            )

            # Restore messages
            for msg_data in data.get("messages", []):
                session.messages.append(ChatMessage(**msg_data))

            # Restore file tree
            def build_file_tree(data: dict) -> FileNode:
                return FileNode(
                    name=data["name"],
                    type=data["type"],
                    children=[build_file_tree(c) for c in data.get("children", [])],
                    content=data.get("content"),
                    language=data.get("language"),
                )

            session.files = [build_file_tree(f) for f in data.get("files", [])]

            # Restore tasks
            for task_data in data.get("tasks", []):
                session.tasks.append(TaskProgress(**task_data))

            # Restore terminal lines
            session.terminal_lines = data.get("terminal_lines", [])

            async with self._lock:
                self._sessions[session_id] = session

            return session
        except Exception as e:
            logger.error(f"Failed to load session {session_id}: {e}")
            return None


# Global session manager instance
_manager: SessionManager | None = None


def get_session_manager(storage_path: Path | None = None) -> SessionManager:
    """Get or create the global session manager."""
    global _manager
    if _manager is None:
        _manager = SessionManager(storage_path)
    return _manager


def reset_session_manager():
    """Reset the session manager (for testing)."""
    global _manager
    _manager = None
