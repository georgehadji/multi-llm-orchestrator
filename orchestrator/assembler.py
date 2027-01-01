"""
Project Assembler
=================
Author: Georgios-Chrysovalantis Chatzivantsidis

Transforms flat task outputs into a real project directory tree by
placing each task's result at its declared ``target_path``.

Usage
-----
When a YAML project file includes a ``tasks:`` section with per-task
``target_path`` fields the assembler writes each output to the correct
location inside *output_dir*, creating subdirectories as needed.

Example YAML fragment::

    tasks:
      - id: task_001
        target_path: src/main.py
      - id: task_002
        target_path: tests/test_main.py
      - id: task_003
        target_path: README.md

If a task has no ``target_path`` the assembler falls back to the flat
``task_NNN_<type><ext>`` naming used by ``output_writer``.

Post-assembly verification
--------------------------
Pass ``verify_cmd`` (e.g. ``"pytest"`` or ``"npm run build"``) to run a
shell command inside the assembled directory.  The result is captured and
returned in ``AssemblyResult.verify_output``.

All filesystem operations use ``pathlib.Path`` and are safe to call from
sync or async code (blocking I/O, but small files only).
"""

from __future__ import annotations

import json
import logging
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from .output_writer import (
    _ext_for,
    _extract_code_for_py_task,
    _render_content,
    _strip_fences,
)
from .safety.secure_execution import PathTraversalError, SecurePath

if TYPE_CHECKING:
    from .models import ProjectState, TaskType

logger = logging.getLogger("orchestrator.assembler")


# ── Result ────────────────────────────────────────────────────────────────────


@dataclass
class AssemblyResult:
    """Summary of a completed assembly run."""

    output_dir: Path
    files_written: list[str] = field(default_factory=list)  # relative paths
    files_skipped: list[str] = field(default_factory=list)  # task_ids with no output
    verify_output: str = ""  # stdout+stderr of verify_cmd
    verify_returncode: int | None = None  # None = not run
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return not self.errors and (self.verify_returncode is None or self.verify_returncode == 0)


# ── Main class ────────────────────────────────────────────────────────────────


class ProjectAssembler:
    """
    Assembles task outputs into a real project directory tree.

    Parameters
    ----------
    state:
        Completed ``ProjectState`` with populated ``results`` and ``tasks``.
    task_paths:
        Optional mapping of ``task_id -> target_path`` that overrides or
        supplements the ``Task.target_path`` field.  Useful when the YAML
        parser supplies per-task paths that the engine does not store in
        ``Task`` objects yet.
    """

    def __init__(
        self,
        state: ProjectState,
        task_paths: dict[str, str] | None = None,
    ) -> None:
        self._state = state
        self._task_paths: dict[str, str] = task_paths or {}

    # ── Public API ────────────────────────────────────────────────────────────

    def assemble(
        self,
        output_dir: str | Path,
        verify_cmd: str = "",
        overwrite: bool = True,
    ) -> AssemblyResult:
        """
        Write task outputs into *output_dir* using declared target paths.

        Parameters
        ----------
        output_dir:
            Root directory for the assembled project.  Created if absent.
        verify_cmd:
            Shell command to run inside *output_dir* after assembly
            (e.g. ``"pytest"`` or ``"npm run build"``).  Skipped if empty.
        overwrite:
            When ``False``, skip files that already exist (idempotent mode).

        Returns
        -------
        AssemblyResult
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        result = AssemblyResult(output_dir=out.resolve())

        order = self._state.execution_order or list(self._state.results.keys())
        for task_id in order:
            task_result = self._state.results.get(task_id)
            task = self._state.tasks.get(task_id)
            if not task_result or not task:
                result.files_skipped.append(task_id)
                continue
            if not task_result.output:
                result.files_skipped.append(task_id)
                continue

            # Resolve destination path
            target = self._task_paths.get(task_id) or (
                task.target_path if hasattr(task, "target_path") else ""
            )
            if target:
                dest = out / target
            else:
                # Fallback: flat name identical to output_writer
                ext = _ext_for(task.type, task_result.output)
                dest = out / f"{task_id}_{task.type.value}{ext}"

            try:
                SecurePath(out, dest.relative_to(out).as_posix())
            except (PathTraversalError, ValueError) as exc:
                msg = f"Refusing to write {task_id} outside the output directory: {exc}"
                logger.error(msg)
                result.errors.append(msg)
                continue

            if dest.exists() and not overwrite:
                logger.debug("Skipping existing file: %s", dest)
                result.files_written.append(dest.relative_to(out).as_posix())
                continue

            # Create parent dirs
            dest.parent.mkdir(parents=True, exist_ok=True)

            # Render content
            content = _render_content_for_ext(task.type, task_result.output, _ext_of(dest))

            try:
                dest.write_text(content, encoding="utf-8")
                # Always use forward slashes so paths are portable in test assertions
                rel = dest.relative_to(out).as_posix()
                result.files_written.append(rel)
                logger.info("Assembled %s -> %s (%d chars)", task_id, rel, len(content))
            except OSError as exc:
                msg = f"Failed to write {dest}: {exc}"
                logger.error(msg)
                result.errors.append(msg)

        # Write summary.json + README.md (same as output_writer for compatibility)
        self._write_manifests(out, result)

        # Optional post-assembly verification
        if verify_cmd:
            result.verify_output, result.verify_returncode = _run_verify(verify_cmd, cwd=out)
            if result.verify_returncode != 0:
                result.errors.append(
                    f"Verification failed (exit {result.verify_returncode}): {verify_cmd}"
                )

        logger.info(
            "Assembly complete: %d files written, %d skipped, %d errors",
            len(result.files_written),
            len(result.files_skipped),
            len(result.errors),
        )
        return result

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _write_manifests(self, out: Path, result: AssemblyResult) -> None:
        """Write assembly-manifest.json listing all assembled files."""
        manifest = {
            "output_dir": str(result.output_dir),
            "files_written": result.files_written,
            "files_skipped": result.files_skipped,
            "task_count": len(self._state.results),
            "project_status": self._state.status.value,
        }
        dest = out / "assembly-manifest.json"
        dest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        logger.info("Wrote assembly-manifest.json")


# ── Content rendering ─────────────────────────────────────────────────────────


def _ext_of(path: Path) -> str:
    """Return the extension that says how to render *path*, for a name without one too."""
    name = path.name.lower()
    if name.startswith("dockerfile"):
        return ".dockerfile"
    if path.suffix or name.startswith(".") or name.endswith("file"):
        return path.suffix  # also .gitignore, Makefile, Procfile
    return ".txt"  # README, LICENSE


def _render_content_for_ext(task_type: TaskType, raw_output: str, ext: str) -> str:
    """
    Render content for an arbitrary file extension (``""`` for a file without one).

    Strategy:
    - Markdown                → return prose as-is
    - ``.txt``, ``.rst``      → strip a fence around the whole text only
    - ``.json``               → parse+pretty-print, fall back to the fenced block
    - ``.py``                 → the Python-aware extractor of output_writer
    - Everything else         → the fenced block in the file's language, else the
                                first one, else the text
    """
    ext_lower = ext.lower()

    if ext_lower in (".md", ".markdown", ".mdx", ".adoc"):
        return raw_output

    if ext_lower in (".txt", ".rst"):
        return _strip_fences(raw_output)

    if ext_lower in (".json", ".py"):
        rendered = _render_content(task_type, raw_output, ext_lower)
        if ext_lower == ".py" or rendered != raw_output:
            return rendered

    # "file.txt" is a stand-in for no extension: any name but Python's default will do.
    return _extract_code_for_py_task(raw_output, f"file{ext_lower or '.txt'}") or raw_output


# ── Verification helper ───────────────────────────────────────────────────────


def _run_verify(cmd: str, cwd: Path) -> tuple[str, int]:
    """
    Run *cmd* in *cwd*, return (combined_output, returncode).

    SECURITY FIX: Uses shlex.split() to parse command safely instead of shell=True.
    This prevents command injection attacks.
    """
    import shlex

    from .secure_execution import CommandInjectionError, SecureSubprocess

    logger.info("Running verification: %s", cmd)

    # Parse command safely - prevents shell injection
    try:
        cmd_parts = shlex.split(cmd)
    except ValueError as e:
        logger.error(f"Invalid command syntax: {e}")
        return f"Invalid command syntax: {e}", 1

    if not cmd_parts:
        logger.error("Empty verify command")
        return "Empty verify command", 1

    try:
        # Use SecureSubprocess which never uses shell=True
        result = SecureSubprocess.run(
            cmd_parts,
            cwd=cwd,
            capture_output=True,
            timeout=300,
        )
        combined = (result.stdout or "") + (result.stderr or "")
        logger.info("Verification exit code: %d", result.returncode)
        return combined, result.returncode
    except CommandInjectionError as e:
        logger.error(f"Security violation in verify command: {e}")
        return f"Security error: {e}", 1
    except subprocess.TimeoutExpired:
        logger.warning("Verification command timed out: %s", cmd)
        return "TIMEOUT", 1
    except Exception as exc:  # noqa: BLE001
        logger.error("Verification command error: %s", exc)
        return str(exc), 1


# ── Convenience function ──────────────────────────────────────────────────────


def assemble_project(
    state: ProjectState,
    output_dir: str | Path,
    task_paths: dict[str, str] | None = None,
    verify_cmd: str = "",
    overwrite: bool = True,
) -> AssemblyResult:
    """
    One-call convenience wrapper around ``ProjectAssembler``.

    Parameters
    ----------
    state:
        Completed project state.
    output_dir:
        Root of the assembled project.
    task_paths:
        Optional ``{task_id: target_path}`` override map.
    verify_cmd:
        Shell command to run for post-assembly verification.
    overwrite:
        Overwrite existing files (default ``True``).
    """
    assembler = ProjectAssembler(state, task_paths=task_paths)
    return assembler.assemble(output_dir, verify_cmd=verify_cmd, overwrite=overwrite)
