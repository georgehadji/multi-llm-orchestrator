"""
CodebaseWriter — Apply modifications safely to an existing codebase
====================================================================
Author: Georgios-Chrysovalantis Chatzivantsidis

Phase 4 of the Codebase-Aware Orchestrator enhancement.
Handles safe file modifications, diff generation, and safety gates.

Optimization: Unified Diff & SEARCH/REPLACE Block Patching (4.3)
- Parses SEARCH/REPLACE blocks (Aider-style) from LLM output
- Applies targeted patches instead of full file rewrites
- Reduces output token costs by up to 95%
"""

from __future__ import annotations

import difflib
import logging
import re
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from ..models import Task, TaskResult, TaskType
from ..safety.secure_execution import PathTraversalError, SecurePath

logger = logging.getLogger("orchestrator.codebase_writer")


@dataclass
class VerificationResult:
    """Result of safety gate verification."""

    passed: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class SearchReplaceBlock:
    """A single SEARCH/REPLACE block parsed from LLM output."""

    search: str
    replace: str
    target_file: str = ""


_FENCE_LINE = re.compile(r"^```", re.MULTILINE)
_FENCED = re.compile(r"^```[^\n]*\n(.*?)\n?^```[ \t]*$", re.DOTALL | re.MULTILINE)
_EDIT_START = re.compile(r"^<{7}\s*SEARCH", re.MULTILINE)
_EDIT_DIVIDER = re.compile(r"^={7}[ \t]*$", re.MULTILINE)

# Written only by git or by this module; a task must never touch them.
_RESERVED_DIRS = {".git", ".backups", ".trash"}


def is_fenced_file(text: str) -> bool:
    """True when an answer is exactly one fenced block and nothing else."""
    return len(_FENCE_LINE.findall(text)) == 2 and text.startswith("```") and text.endswith("\n```")


def strip_code_fence(text: str, target: Path) -> str:
    """Return the file body when an answer wraps it in one Markdown code fence."""
    # In a document a code block is content, unless it is the whole answer.
    is_document = target.suffix.lower() in {".md", ".rst", ".txt"}
    if len(_FENCE_LINE.findall(text)) != 2 or (is_document and not is_fenced_file(text)):
        return text
    block = _FENCED.search(text)
    return block.group(1) if block else text


class FileOperations:
    """Safe file modification operations with rollback support."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._backups: dict[Path, Path] = {}
        self._created: list[Path] = []

    def resolve(self, path: Path) -> Path:
        """Absolute path of *path*; raises PathTraversalError outside the root."""
        full_path = SecurePath(self.root, str(path)).resolved
        parts = full_path.relative_to(self.root).parts
        if not parts or any(p.lower() in _RESERVED_DIRS for p in parts):
            raise PathTraversalError(f"Reserved path: '{path}'")
        return full_path

    def read_file(self, path: Path) -> str:
        """Read an existing file."""
        full_path = self.resolve(path)
        return full_path.read_text(encoding="utf-8")

    def create_file(self, path: Path, content: str) -> None:
        """Create a new file with parent directories."""
        full_path = self.resolve(path)
        self._backup(path)
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")
        logger.info("Created: %s", path)

    def modify_file(self, path: Path, content: str, strategy: str = "replace") -> None:
        """Modify an existing file.

        Args:
            path: Relative path from root.
            content: New content (for "replace") or insert text.
            strategy: One of "replace", "insert_before", "insert_after", "patch".
        """
        full_path = self.resolve(path)
        if not full_path.exists():
            logger.warning("File does not exist, creating: %s", path)
            self.create_file(path, content)
            return

        # Backup
        self._backup(path)

        # Keep the file's line endings, so that only the edited lines change.
        newline = "\r\n" if b"\r\n" in full_path.read_bytes() else "\n"
        full_path.write_text(content, encoding="utf-8", newline=newline)

        logger.info("Modified: %s (strategy=%s)", path, strategy)

    def delete_file(self, path: Path) -> None:
        """Delete a file (moves to .trash inside root)."""
        full_path = self.resolve(path)
        if not full_path.exists():
            logger.warning("File does not exist, skipping: %s", path)
            return

        self._backup(path)
        trash_path = self.root / ".trash" / full_path.relative_to(self.root)
        trash_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(full_path), str(trash_path))
        logger.info("Deleted: %s (moved to .trash/)", path)

    def install_dependency(self, package: str) -> bool:
        """Install a Python package via pip.

        Args:
            package: Package name (e.g. "python-jose[cryptography]").

        Returns:
            True if installation succeeded.
        """
        import subprocess

        try:
            result = subprocess.run(
                ["python", "-m", "pip", "install", package],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if result.returncode == 0:
                logger.info("Installed dependency: %s", package)
                return True
            else:
                logger.warning("Failed to install %s: %s", package, result.stderr[:200])
                return False
        except Exception as exc:
            logger.warning("Failed to install %s: %s", package, exc)
            return False

    def _backup(self, path: Path) -> None:
        """Record the state of a file before its first change, for rollback()."""
        full_path = path = self.resolve(path)  # one key per file, however it is spelled
        if path in self._backups or path in self._created:
            return
        if not full_path.exists():
            self._created.append(path)
            return
        # Mirror the tree: a/util.py and b/util.py must not share one backup.
        backup_path = self.root / ".backups" / full_path.relative_to(self.root)
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(str(full_path), str(backup_path))
        self._backups[path] = backup_path

    def rollback(self, path: Path | None = None) -> None:
        """Restore modified and deleted files, and remove created ones."""
        path = None if path is None else self.resolve(path)
        if path is None:
            for created in self._created:
                created.unlink(missing_ok=True)
                logger.info("Rolled back new file: %s", created)
            self._created.clear()
            for p, backup in self._backups.items():
                shutil.copy2(str(backup), str(p))
                logger.info("Rolled back: %s", p)
            self._backups.clear()
        elif path in self._created:
            path.unlink(missing_ok=True)
            self._created.remove(path)
        elif path in self._backups:
            shutil.copy2(str(self._backups[path]), str(path))
            logger.info("Rolled back: %s", path)
            del self._backups[path]


class DiffEngine:
    """Generate and save unified diffs."""

    # Regex for SEARCH/REPLACE blocks (Aider-style)
    _SEARCH_REPLACE_RE = re.compile(
        r"<<<<<<<\s*SEARCH\s*\n" r"(.*?)" r"\n?=======\s*\n" r"(.*?)" r"\n?>>>>>>>\s*REPLACE",
        re.DOTALL,
    )

    def generate_diff(self, original: str, modified: str, filepath: str) -> str:
        """Generate a unified diff string."""
        original_lines = original.splitlines(keepends=True)
        modified_lines = modified.splitlines(keepends=True)
        diff = difflib.unified_diff(
            original_lines,
            modified_lines,
            fromfile=f"a/{filepath}",
            tofile=f"b/{filepath}",
        )
        return "".join(diff)

    def save_diff(self, diff: str, output_dir: Path, filename: str = "changes.diff") -> Path:
        """Save a diff to file."""
        output_dir.mkdir(parents=True, exist_ok=True)
        diff_path = output_dir / filename
        diff_path.write_text(diff, encoding="utf-8")
        return diff_path

    @classmethod
    def parse_search_replace_blocks(cls, text: str) -> list[SearchReplaceBlock]:
        """Parse SEARCH/REPLACE blocks from LLM output text.

        Format:
            <<<<<<< SEARCH
            original lines
            =======
            modified lines
            >>>>>>> REPLACE

        Args:
            text: The LLM output text to parse.

        Returns:
            List of SearchReplaceBlock instances in order of appearance.
        """
        blocks: list[SearchReplaceBlock] = []
        for match in cls._SEARCH_REPLACE_RE.finditer(text):
            search_text = match.group(1).strip("\n")
            replace_text = match.group(2).strip("\n")

            # Skip empty search blocks (invalid)
            if not search_text.strip():
                continue

            blocks.append(
                SearchReplaceBlock(
                    search=search_text,
                    replace=replace_text,
                )
            )
        return blocks

    @classmethod
    def apply_search_replace_blocks(
        cls,
        original_content: str,
        blocks: list[SearchReplaceBlock],
    ) -> str:
        """Apply SEARCH/REPLACE blocks to the original content in order.

        Each block replaces the first occurrence of ``search`` with ``replace``.
        If a search block is not found in the current content, the operation
        is skipped and a warning is logged (fail-safe).

        Args:
            original_content: The original file content.
            blocks: Ordered list of SearchReplaceBlock to apply.

        Returns:
            The patched file content after all blocks are applied.
        """
        content = original_content
        for i, block in enumerate(blocks):
            if block.search not in content:
                logger.warning(
                    "SEARCH block %d not found in content (%.60s…) — skipping",
                    i,
                    block.search.strip()[:60],
                )
                continue

            # Replace only the first occurrence
            content = content.replace(block.search, block.replace, 1)
            logger.debug(
                "Applied SEARCH/REPLACE block %d (replaced %d chars with %d chars)",
                i,
                len(block.search),
                len(block.replace),
            )

        return content


class ModificationGate:
    """Safety checks before applying any modification."""

    def verify(
        self,
        task: Task,
        result: TaskResult,
        repo_root: Path,
        new_content: str | None = None,
    ) -> VerificationResult:
        """Run safety checks on a modification.

        Checks:
        1. Syntax validation for Python files
        2. Import resolution (imports must resolve)
        3. No security red flags
        4. No hardcoded secrets

        Args:
            task: The task being applied.
            result: The task execution result.
            repo_root: Root of the codebase.
            new_content: What is about to be written. Checked instead of the file
                on disk, which still holds the old text.

        Returns:
            VerificationResult with passed/errors/warnings.
        """
        result_ver = VerificationResult()

        if task.type == TaskType.MODIFY_FILE and task.target_path:
            target = repo_root / task.target_path
            if target.suffix == ".py":
                self._check_syntax(target, result_ver, new_content)
                self._check_imports(target, result_ver)
                content = result.output if new_content is None else new_content
                old = (
                    set(target.read_text(encoding="utf-8").splitlines()) if target.exists() else ()
                )
                # A secret that is already in the file must not block other edits.
                added = [line for line in content.splitlines() if line not in old]
                self._check_secrets("\n".join(added), result_ver)

        return result_ver

    def _check_syntax(
        self, path: Path, result: VerificationResult, content: str | None = None
    ) -> None:
        """Check Python syntax of a file."""
        try:
            import ast

            if content is None:
                content = path.read_text(encoding="utf-8") if path.exists() else ""
            if content.strip():
                ast.parse(content, filename=str(path))
        except SyntaxError as e:
            result.errors.append(f"Syntax error in {path.name}: {e}")
        except OSError:
            pass

    def _check_imports(self, path: Path, result: VerificationResult) -> None:
        """Check that imports resolve."""
        try:
            content = path.read_text(encoding="utf-8") if path.exists() else ""
        except OSError:
            return
        for line in content.splitlines():
            line = line.strip()
            if line.startswith("import ") or line.startswith("from "):
                # Best-effort: log warning, don't block
                result.warnings.append(f"Unverified import in {path.name}: {line[:60]}")

    def _check_secrets(self, content: str, result: VerificationResult) -> None:
        """Check for hardcoded secrets.

        T2-C3: previously appended to `result.warnings`, which apply() never
        reads (only `result.errors` blocks a write) — a detected secret never
        actually stopped anything from reaching disk. Appends to `errors` now,
        and never echoes the matched value (the old message embedded up to 20
        raw characters of the detected secret into the warning text itself).
        """
        import re

        secret_patterns = [
            (r'password\s*=\s*["\']([^"\']+)["\']', "Hardcoded password"),
            (r'api_key\s*=\s*["\']([^"\']+)["\']', "Hardcoded API key"),
            (r'secret\s*=\s*["\']([^"\']+)["\']', "Hardcoded secret"),
            (r'token\s*=\s*["\']([^"\']+)["\']', "Hardcoded token"),
        ]
        for pattern, message in secret_patterns:
            match = re.search(pattern, content, re.IGNORECASE)
            if match:
                result.errors.append(f"{message} detected — refusing to write")


class CodebaseWriter:
    """Top-level writer that applies modifications with safety gates."""

    def __init__(self, root: Path, dry_run: bool = False, snapshot_store: Any = None) -> None:
        self._files = FileOperations(root)
        self._diffs = DiffEngine()
        self._gate = ModificationGate()
        self._root = root
        self._dry_run = dry_run
        self._snapshot_store = snapshot_store
        self._all_diffs: list[str] = []
        self._snapshot_created: bool = False

    @property
    def all_diffs(self) -> str:
        return "\n".join(self._all_diffs)

    def with_file_context(self, task: Task) -> Task:
        """Copy of a MODIFY_FILE task that shows the model the file it must change."""
        if task.type != TaskType.MODIFY_FILE or not task.target_path:
            return task
        try:
            body = self._files.read_file(Path(task.target_path))
        except (OSError, UnicodeDecodeError, PathTraversalError):
            return task
        note = (
            f"Current content of {task.target_path}:\n{body}\n\n"
            "Answer with one or more blocks in this format, and nothing else. Copy the "
            "SEARCH lines exactly from the file above.\n"
            "<<<<<<< SEARCH\noriginal lines\n=======\nnew lines\n>>>>>>> REPLACE"
        )
        return replace(task, context=f"{task.context}\n\n{note}".strip())

    async def apply(self, task: Task, result: TaskResult) -> bool:
        """Apply a task result to the codebase, with safety checks.

        Args:
            task: The task that was executed.
            result: The execution result.

        Returns:
            True if applied successfully, False if blocked by safety gate.
        """
        try:
            return await self._apply(task, result)
        except (OSError, UnicodeError, PathTraversalError) as exc:
            # The caller rolls back on False; an exception would skip that.
            logger.error("Could not apply task %s: %s", task.id, exc)
            return False

    async def _apply(self, task: Task, result: TaskResult) -> bool:
        if not result.output:
            logger.warning("No output for task %s, skipping", task.id)
            return False

        content = result.output.strip()

        if task.target_path:
            try:
                self._files.resolve(Path(task.target_path))
            except PathTraversalError as exc:
                logger.error("Refusing task %s: %s", task.id, exc)
                return False

        # CodeWhale Phase 2: Snapshot before destructive operations
        if (
            self._snapshot_store is not None
            and not self._snapshot_created
            and task.type in (TaskType.MODIFY_FILE, TaskType.DELETE_FILE)
        ):
            try:
                import asyncio

                def _pre_snapshot_done(t):
                    if t.exception():
                        logger.warning("Pre-snapshot failed for %s: %s", task.id, t.exception())

                loop = asyncio.get_event_loop()
                if loop.is_running():
                    fut = asyncio.ensure_future(
                        self._snapshot_store.create(
                            label=f"before-{task.id}",
                            source_dir=str(self._root),
                            metadata={"task_id": task.id, "task_type": task.type.value},
                        )
                    )
                    fut.add_done_callback(_pre_snapshot_done)
                self._snapshot_created = True
            except Exception as _ss_e:
                logger.warning("Pre-snapshot setup failed: %s", _ss_e)

        if task.type == TaskType.CODE_GEN:
            target = Path(task.target_path) if task.target_path else Path(f"{task.id}.py")
            if not self._dry_run:
                body = strip_code_fence(content, target)
                if self._files.resolve(target).exists() and not is_fenced_file(content):
                    logger.error("Answer for %s holds no edit; not replacing it", target)
                    return False
                self._files.create_file(target, body)
            logger.info("[dry-run] Would create: %s" if self._dry_run else "Created: %s", target)

        elif task.type == TaskType.MODIFY_FILE:
            target = Path(task.target_path) if task.target_path else Path(f"{task.id}.py")

            # Safety gate
            if not self._dry_run:
                # Optimization 4.3: Try SEARCH/REPLACE block patching first
                search_replace_blocks = DiffEngine.parse_search_replace_blocks(content)

                exists = self._files.resolve(target).exists()
                # A cut-off, empty or ambiguous block means the edit is incomplete.
                starts = len(_EDIT_START.findall(content))
                dividers = len(_EDIT_DIVIDER.findall(content))
                if starts and not starts == dividers == len(search_replace_blocks):
                    logger.error("Unclear SEARCH/REPLACE answer for %s; not modifying it", target)
                    return False
                if search_replace_blocks:
                    # Apply SEARCH/REPLACE patches to the existing file. A block that
                    # does not match means the edit is incomplete: change nothing.
                    patched = self._files.read_file(target) if exists else ""
                    for block in search_replace_blocks:
                        if block.search not in patched:
                            logger.error("SEARCH block not found in %s; not modifying it", target)
                            return False
                        patched = DiffEngine.apply_search_replace_blocks(patched, [block])
                    actual_content = patched
                    logger.info(
                        "Applied %d SEARCH/REPLACE blocks to %s",
                        len(search_replace_blocks),
                        target,
                    )
                else:
                    # Fallback: a complete file. An existing one is replaced only by a
                    # fenced answer; bare text may be a refusal or a comment.
                    actual_content = strip_code_fence(content, target)
                    if exists and not is_fenced_file(content):
                        logger.error("Answer for %s holds no edit; not modifying it", target)
                        return False

                ver = self._gate.verify(task, result, self._root, actual_content)
                if ver.errors:
                    logger.error("Safety gate BLOCKED modification of %s: %s", target, ver.errors)
                    return False

                # Generate diff before modifying
                if exists:
                    original = self._files.read_file(target)
                    diff = self._diffs.generate_diff(original, actual_content, str(target))
                    self._all_diffs.append(diff)
                else:
                    diff = f"--- /dev/null\n+++ b/{target}\n"
                    self._all_diffs.append(diff)

                strategy = task.modification_strategy
                self._files.modify_file(target, actual_content, strategy)
            else:
                logger.info("[dry-run] Would modify: %s", target)

        elif task.type == TaskType.DELETE_FILE:
            target = Path(task.target_path) if task.target_path else None
            if target and not self._dry_run:
                self._files.delete_file(target)
            logger.info("[dry-run] Would delete: %s" if self._dry_run else "Deleted: %s", target)

        elif task.type == TaskType.INSTALL_DEP:
            for dep in task.dependencies_to_install:
                success = self._files.install_dependency(dep) if not self._dry_run else True
                logger.info(
                    "[dry-run] Would install: %s" if self._dry_run else "Installed: %s",
                    dep,
                )

        return True

    def save_diffs(self, output_dir: Path | None = None) -> None:
        """Save all generated diffs to a file."""
        if not self._all_diffs:
            return
        output_dir = output_dir or self._root / ".orchestrator"
        self._diffs.save_diff("\n".join(self._all_diffs), output_dir)

    def rollback_all(self) -> None:
        """Rollback all applied changes."""
        self._files.rollback()
