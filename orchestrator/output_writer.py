"""
Output Directory Writer
=======================
Author: Georgios-Chrysovalantis Chatzivantsidis
Writes structured output from a completed ProjectState to a directory.

Directory layout:
    <output_dir>/
    ├── task_001_code_generation.py    # code tasks  → .py
    ├── task_002_code_review.md        # prose tasks → .md
    ├── task_003_data_extraction.json  # data tasks  → .json (fallback .md)
    ...
    ├── app/                           # extracted multi-file code (if detected)
    ├── src/                           # production-ready project structure
    │   └── <package_name>/
    │       ├── domain/                # business logic
    │       ├── application/           # use cases
    │       ├── infrastructure/        # external services
    │       ├── config.py              # pydantic settings
    │       ├── exceptions.py          # exception hierarchy
    │       └── logging.py             # structured logging
    ├── tests/                         # test suite
    ├── docs/                          # documentation
    ├── main.py                        # CLI entry point
    ├── pyproject.toml                 # modern Python packaging
    ├── Makefile                       # development tasks
    ├── Dockerfile                     # multi-stage container build
    ├── .github/workflows/ci.yml       # CI/CD pipeline
    ├── .env.example                   # configuration template
    ├── summary.json                   # machine-readable results
    └── README.md                      # human-readable summary

Called from cli.py after run_project() returns.

Improvement 7 — Code Extractor:
    When a task output contains multiple named code blocks (e.g. **src/App.tsx**
    followed by a fenced block), extract each file and write it to output_dir/app/.
    This turns "here is all the code" LLM prose into a runnable project structure.

Improvement 10 — Project Assembler:
    Automatically generates main.py entry point, config.py, pyproject.toml, Makefile
    and other files to create a runnable, integrated project from task files.
    Uses AST-based dependency detection for accurate import extraction.
"""

from __future__ import annotations

import ast
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from .domain.task_outcome import was_scored
from .application.project_layout import is_planned
from .models import ProjectState, TaskType

# Code validation for clean code generation
# Import post-processor for fixing common LLM mistakes
from .code_post_processor import post_process_code
from .quality.validators import json_text

# Try to import code_validator, but don't fail if circular import exists
try:
    from .code_validator import (
        validate_code as _original_validate_code,
        extract_code_from_llm_response,
    )

    HAS_CODE_VALIDATOR = True

    def validate_code(code: str, filename: str = "") -> tuple[bool, list[str]]:
        """Wrapper to normalize ValidationResult to tuple."""
        result = _original_validate_code(code, filename=filename)
        return result.is_valid, result.errors

except ImportError:
    # Fallback: use syntax validation via ast module
    HAS_CODE_VALIDATOR = False
    validate_code = None
    extract_code_from_llm_response = None

    def validate_code(code: str, filename: str = "") -> tuple[bool, list[str]]:
        """Fallback validation using ast module."""
        import ast

        try:
            ast.parse(code)
            return True, []
        except SyntaxError as e:
            return False, [f"Syntax error at line {e.lineno}: {e.msg}"]


logger = logging.getLogger("orchestrator.output_writer")


# ── Code Extractor (Improvement 7) ───────────────────────────────────────────

# Matches: **path/to/file.ext** or **`path/to/file.ext`** (bold filename header)
# Also matches dotfiles like **.gitignore** (leading dot, no extension)
_FILENAME_HEADER = re.compile(
    r"\*\*`?(\.?[a-zA-Z0-9_@-][a-zA-Z0-9_./ @-]*\.[a-zA-Z0-9]{1,6}|" r"\.[a-zA-Z0-9_-]+)`?\*\*"
)

# Matches a fenced code block (``` ... ```) with optional language tag
_CODE_FENCE = re.compile(r"```(?:\w+)?\n(.*?)```", re.DOTALL)

# Extensions we consider "source code" worth extracting
_SOURCE_EXTS = {
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".cjs",
    ".py",
    ".css",
    ".scss",
    ".html",
    ".json",
    ".toml",
    ".yaml",
    ".yml",
    ".env",
    ".md",
    ".sh",
    ".sql",
    ".jl",
    ".gitignore",
    ".eslintrc",
    ".prettierrc",
}

# Min characters to bother writing (skip near-empty stubs)
_MIN_CONTENT_LEN = 20


def extract_named_files(text: str) -> dict[str, str]:
    """
    Extract named code files from LLM output.

    Looks for the pattern:
        **src/store/appStore.ts**
        ```typescript
        <code content>
        ```

    Returns a dict of {relative_path: code_content}.
    Paths are normalised (no leading slash, no ``..``).
    """
    files: dict[str, str] = {}
    # Split on filename headers; keep delimiters so we can pair them with blocks
    parts = _FILENAME_HEADER.split(text)
    # parts alternates: [prose, filename, prose_after, filename2, prose_after2, ...]
    # Index 0: text before first header; odd indices: filenames; even indices > 0: text after
    i = 1
    while i < len(parts):
        candidate_path = parts[i].strip()
        following_text = parts[i + 1] if i + 1 < len(parts) else ""
        i += 2

        # Only extract recognised source extensions
        suffix = Path(candidate_path).suffix.lower()
        if suffix not in _SOURCE_EXTS and not candidate_path.startswith("."):
            continue

        # Sanitise path: strip leading slashes, reject traversal
        clean_path = candidate_path.lstrip("/\\").replace("\\", "/")
        if ".." in clean_path.split("/"):
            continue

        # Find the first code fence in the text immediately after the header
        # (it must start in the first ~3000 chars, to avoid grabbing a distant block)
        fence_match = _CODE_FENCE.search(following_text)
        if not fence_match or fence_match.start() > 3000:
            continue

        content = fence_match.group(1)
        if len(content.strip()) < _MIN_CONTENT_LEN:
            continue

        # Last-write-wins if the same path appears twice
        files[clean_path] = content

    return files


def write_extracted_files(
    files: dict[str, str],
    output_dir: Path,
) -> list[str]:
    """
    Write extracted {path: content} files under output_dir.
    Creates parent directories as needed.
    Returns list of written relative paths.
    """
    written: list[str] = []
    for rel_path, content in files.items():
        dest = output_dir / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content, encoding="utf-8")
        written.append(rel_path)
        logger.debug("Extracted: %s (%d chars)", rel_path, len(content))
    return written


# ── Extension mapping per TaskType ───────────────────────────────────────────
_EXT: dict[TaskType, str] = {
    TaskType.CODE_GEN: ".py",
    TaskType.CODE_REVIEW: ".md",
    TaskType.REASONING: ".md",
    TaskType.WRITING: ".md",
    TaskType.DATA_EXTRACT: ".json",  # falls back to .md if output is not valid JSON
    TaskType.SUMMARIZE: ".md",
    TaskType.EVALUATE: ".md",
}

# Language tag of a fenced block → file extension
_LANG_EXT: dict[str, str] = {
    "python": ".py",
    "python3": ".py",
    "py": ".py",
    "dockerfile": ".dockerfile",
    "yaml": ".yaml",
    "yml": ".yaml",
    "proto": ".proto",
    "protobuf": ".proto",
    "bash": ".sh",
    "sh": ".sh",
    "toml": ".toml",
    "sql": ".sql",
    "xml": ".xml",
    "ini": ".ini",
    "html": ".html",
    "css": ".css",
    "scss": ".scss",
    "javascript": ".js",
    "js": ".js",
    "typescript": ".ts",
    "ts": ".ts",
    "jsx": ".jsx",
    "tsx": ".tsx",
    "julia": ".jl",
    "jl": ".jl",
}

# The same for files that only a task's target path can ask for
_TARGET_LANG_EXT: dict[str, str] = {
    **_LANG_EXT,
    "json": ".json",
    "jsonc": ".json",
    "shell": ".sh",
    "zsh": ".sh",
    "rust": ".rs",
    "rs": ".rs",
    "go": ".go",
    "golang": ".go",
    "java": ".java",
    "kotlin": ".kt",
    "ruby": ".rb",
    "c": ".c",
    "cpp": ".cpp",
    "c++": ".cpp",
    "csharp": ".cs",
    "cs": ".cs",
    "c#": ".cs",
    "swift": ".swift",
    "php": ".php",
    "vue": ".vue",
    "svelte": ".svelte",
}

# A model may tag any of these files as plain JavaScript or TypeScript.
_SCRIPT_EXTS = {".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs"}

# The line that opens a fenced block: on its own, in a list item, or after prose
# if it has a language tag. "```pip install x```" on one line opens nothing.
_OPENING_FENCE = re.compile(
    r"(?:[^`\n]*[ \t](?=`{3,}[\w+#.-]+\s*$)|[ \t]*(?:(?:[-*>]|\d+[.)])[ \t]+)?)"
    r"(`{3,})([\w+#.-]*)[^`\n]*$"
)
_TAGGED_FENCE = re.compile(r"[ \t]*(`{3,})([\w+#.-]+)[^`\n]*$")
_CLOSING_FENCE = re.compile(r"(`{3,})\s*$")

# Text that starts as code and not as prose, a heading or a file name over a fence.
# shortcut: a guess from the first two lines, replace it if answers get a fixed format
_STARTS_AS_CODE = re.compile(
    r"\s*(?:#!|(?:const|let|var|function|class|import|export)\s"
    r"|(?![\w./-]+\.\w+:?\s*\n|<think)(?:[a-z_][\w.-]*\s*[:={(]|[@.$_{</])"
    r"[^\n]*\n\s*[^\s`])"
)


def write_output_dir(
    state: ProjectState,
    output_dir: str | Path,
    project_id: str = "",
    delivery: Any = None,
) -> Path:
    """
    Write all task outputs + summary files to output_dir.
    Creates the directory (and parents) if it does not exist.
    Returns the resolved absolute Path of the output directory.

    Improvement 7 — Code Extractor:
        For CODE_GEN tasks that contain multiple named file blocks (e.g. **src/App.tsx**),
        each file is extracted and written to output_dir/app/<path>.
        A single task can produce an entire project tree this way.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    file_map: dict[str, str] = {}  # task_id -> raw task filename
    extracted_total: dict[str, str] = {}  # rel_path -> content (across all tasks)

    planned = is_planned(state.tasks)
    order = state.execution_order or list(state.results.keys())
    for task_id in order:
        result = state.results.get(task_id)
        task = state.tasks.get(task_id)
        if not result or not task:
            continue
        if not result.output:
            continue  # skip skipped/empty tasks
        if planned and task.type == TaskType.CODE_GEN and task.target_path:
            file_map[task_id] = task.target_path  # write_planned_project writes it
            continue

        ext = _ext_for(
            task.type, result.output, target_language=getattr(task, "target_language", "")
        )
        # Second guard: ids are checked at decomposition, but never trust a path part.
        filename = f"{Path(str(task_id)).name}_{task.type.value}{ext}"
        dest = out / filename

        content = _render_content(task.type, result.output, ext, filename)

        # CRITICAL: Code validation before saving (prevent invalid code)
        if ext == ".py" and validate_code:
            is_valid, errors = validate_code(content, filename=filename)
            if not is_valid:
                error_msg = "; ".join(errors) if errors else "Unknown error"
                logger.error(f"❌ Code validation failed for {filename}: {error_msg}")

                # CRITICAL FIX: Don't write invalid code - create error placeholder instead
                content = f'''# CODE GENERATION FAILED - SYNTAX ERROR
# File: {filename}
# Task: {task_id}
# Validation Errors: {error_msg}

"""
ERROR: The generated code failed validation and cannot be executed.
Original output had {len(content)} characters.

Validation Errors:
{error_msg}

Please regenerate this file.
"""

raise RuntimeError(
    f"Code generation failed for {filename}: {error_msg}"
)
'''
                # Mark task as failed in the file map
                file_map[task_id] = f"FAILED_{filename}"
                (out / f"FAILED_{filename}").write_text(content, encoding="utf-8")
                dest.unlink(missing_ok=True)  # a previous run's code must not linger
                logger.error(f"  → Wrote error placeholder: FAILED_{filename}")
                continue  # Skip to next task - don't process this invalid code further

        dest.write_text(content, encoding="utf-8")
        file_map[task_id] = filename
        logger.info(f"Wrote {filename} ({len(content)} chars, score={result.score:.3f})")

        # Improvement 7: extract named files for CODE_GEN tasks
        if task.type == TaskType.CODE_GEN and not planned:
            named = extract_named_files(result.output)
            if named:
                extracted_total.update(named)
                logger.info(
                    "  → Extracted %d named files from %s: %s",
                    len(named),
                    task_id,
                    ", ".join(list(named.keys())[:5]) + ("…" if len(named) > 5 else ""),
                )

    # Write all extracted files under output_dir/app/
    if extracted_total:
        app_dir = out / "app"
        written = write_extracted_files(extracted_total, app_dir)
        logger.info("Code Extractor: wrote %d files to %s/app/", len(written), out.name)
        _write_app_readme(app_dir, written, state, project_id)

    _write_summary_json(state, out, file_map, project_id, delivery)
    if planned:
        from .project_mgmt.planned import write_planned_project

        write_planned_project(out, state, delivery)
        return out.resolve()

    _write_readme(state, out, file_map, project_id, extracted_count=len(extracted_total))

    # Improvement 10: Generate integrated project files using ProjectAssembler
    # Only for Python projects — skip for HTML/CSS/JS/frontend projects
    _py_exts = {".py", ".toml", ".dockerfile", ".yaml", ".yml"}
    _non_py_count = sum(1 for f in file_map.values() if Path(f).suffix not in _py_exts)
    _py_count = sum(1 for f in file_map.values() if Path(f).suffix in _py_exts)
    _is_python_project = _py_count > _non_py_count or (_py_count == 0 and _non_py_count == 0)

    if _is_python_project:
        try:
            from .project_assembler import ProjectAssembler

            assembler = ProjectAssembler(out, state)
            created_files = assembler.assemble()
            logger.info("Project Assembler: created %d integrated files", len(created_files))
        except Exception as e:
            logger.error(
                "Project Assembler failed: %s. Continuing with task files only.", e, exc_info=True
            )
    else:
        logger.info(
            "Skipping Python ProjectAssembler — detected %d non-Python files vs %d Python files",
            _non_py_count,
            _py_count,
        )
        # ── Web Project Assembler ───────────────────────────────────────
        try:
            from .web_assembler import WebProjectAssembler

            web = WebProjectAssembler()
            web_files = web.assemble(out, state)
            logger.info("Web Assembler: created %d files in app/", len(web_files))
        except Exception as e:
            logger.warning(f"Web Assembler failed: {e}. Continuing with raw task files.")

    resolved = out.resolve()
    logger.info(f"Output written to: {resolved}")
    return resolved


# ── Internal helpers ──────────────────────────────────────────────────────────


def _ext_for(task_type: TaskType, output: str, target_language: str = "") -> str:
    """
    Determine the file extension for a task output.

    For CODE_GEN tasks, inspect the first fenced code block's language tag to
    choose the correct extension — Dockerfile, YAML, proto, etc. are common
    outputs that should NOT be saved as .py files.

    If no fenced block is detected and ``target_language`` is provided (from
    the Task model), use it as a fallback extension (e.g. "html" → ".html").

    DATA_EXTRACT falls back to .md if the output is not valid JSON.
    """
    ext = _EXT.get(task_type, ".md")

    if ext == ".py":
        if "```" in output and _is_python(output):
            return ".py"  # a fence in a docstring
        _target_to_ext = {
            "html": ".html",
            "css": ".css",
            "scss": ".scss",
            "javascript": ".js",
            "js": ".js",
            "typescript": ".ts",
            "ts": ".ts",
            "jsx": ".jsx",
            "tsx": ".tsx",
            "python": ".py",
            "julia": ".jl",
        }
        target_ext = _target_to_ext.get(target_language, ".py")
        # Peek at the first fenced block language tag
        exts = [_LANG_EXT.get(lang, ".py") for lang, _ in _code_blocks(output) if lang]
        if exts and exts[0] == ".sh" and target_ext in exts:
            return target_ext  # the shell block only says what to install
        if exts and exts[0] != ".py":
            return exts[0]
        # Fallback: use target_language from Task model if available
        if target_language:
            return target_ext
        # Default: keep .py for actual Python code
        return ".py"

    if ext == ".json":
        try:
            json.loads(json_text(output))
        except (json.JSONDecodeError, ValueError):
            ext = ".md"
    return ext


def _render_content(task_type: TaskType, raw_output: str, ext: str, filename: str = "") -> str:
    """
    Render the file content for a task output.

    .py   → strip markdown fences, return first Python code block only
    .json → strip fences, parse and pretty-print JSON
    .md   → return raw output as-is (LLM prose is already markdown-compatible)

    For .py tasks, if the output actually contains a non-Python code block
    (Dockerfile, YAML, proto, shell script), return that block as-is rather
    than running the Python extractor which would truncate to a few chars.
    """
    if ext == ".py":
        return _extract_code_for_py_task(raw_output, filename)
    if ext in (
        ".html",
        ".css",
        ".scss",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".dockerfile",
        ".yaml",
        ".sh",
        ".toml",
        ".sql",
        ".xml",
        ".ini",
        ".proto",
        ".jl",
    ):
        # For non-Python code blocks: extract the matching fenced block, or strip fences
        return _extract_code_for_py_task(raw_output, filename or f"file{ext}")
    if ext == ".json":
        try:
            parsed = json.loads(json_text(raw_output))
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except (json.JSONDecodeError, ValueError):
            return raw_output
    # .md and everything else: return as-is
    return raw_output


def _extract_python(text: str, filename: str = "") -> str:
    """Alias kept for backward compatibility with existing tests."""
    return _extract_code_for_py_task(text, filename)


def _extract_code_for_py_task(text: str, filename: str = "") -> str:
    """
    Extract the code of one file from a task output.

    The extension of *filename* says which language is wanted; without one it is
    Python. Strategy:
    1. Text that is code already → unchanged, even with fences in a docstring
    2. The first fenced block in the wanted language, else the first one that is
       not a shell command, else the first one
    3. Python only: from the first top-level Python statement at column 0
    4. Otherwise the text, without a fence that was never closed

    Python code also gets post-processing for common LLM mistakes. A block in
    another language (Dockerfile, YAML, proto…) is returned as it is.
    """
    ext = Path(filename).suffix.lower() or ".py"
    is_python = ext == ".py"

    if "```" in text:
        if is_python and _is_python(text):
            return post_process_code(text, filename)
        if not is_python and (_STARTS_AS_CODE.match(text) or _fence_in_docstring(text)):
            return text

    blocks = _code_blocks(text)
    if blocks:
        lang, code = next(
            (b for b in blocks if _same_language(b[0], ext)),
            next((b for b in blocks if not _same_language(b[0], ".sh")), blocks[0]),
        )
        if not is_python or (lang and not _same_language(lang, ext)):
            return code
    elif not is_python:
        return _strip_fences(text)
    else:
        m = re.search(
            r"^(import |from \w|def |class |@\w|if __name__|async def )", text, re.MULTILINE
        )
        code = text[m.start() :] if m else text

    # Fix common LLM mistakes (JS comments, fake imports, etc.)
    return post_process_code(code, filename)


def _fence_in_docstring(text: str) -> bool:
    """True if the first fence is an example in a docstring, so that *text* is bare code."""
    return text[: text.index("```")].count('"""') % 2 == 1


def _code_blocks(text: str, nested: bool = True) -> list[tuple[str, str]]:
    """
    Return (language tag, code) of each fenced block in *text*.

    A tagged fence inside a block opens an example that belongs to the block. If
    the fences then do not add up, one was not closed: the text is read again with
    each tagged fence starting a block of its own. The last block may be cut off.
    """
    blocks: list[tuple[str, str]] = []
    body: list[str] | None = None
    fence = lang = ""
    depth = 0
    has_inner = False

    for line in text.splitlines(keepends=True):
        if body is not None:
            inner = _TAGGED_FENCE.match(line)
            closing = _CLOSING_FENCE.search(line)
            if inner and len(inner[1]) >= len(fence):
                if nested:
                    depth += 1
                    has_inner = True
                else:
                    blocks.append((lang, "".join(body)))
                    body = None
            elif closing and len(closing[1]) >= len(fence) and "```" not in line[: closing.start()]:
                if not depth:
                    rest = line[: closing.start()]
                    blocks.append((lang, "".join(body) + (rest if rest.strip() else "")))
                    body = None
                    continue
                depth -= 1
        if body is not None:
            body.append(line)
        elif opening := _OPENING_FENCE.match(line):
            fence, lang, body = opening[1], opening[2].lower(), []

    if body is not None:
        if has_inner:
            return _code_blocks(text, nested=False)
        if "".join(body).strip():
            blocks.append((lang, "".join(body)))
    return blocks


def _same_language(lang: str, ext: str) -> bool:
    """True if a block tagged *lang* holds the language of a file with extension *ext*."""
    lang_ext = _TARGET_LANG_EXT.get(lang)
    if ext == ".yml":
        ext = ".yaml"
    return lang_ext == ext or (lang_ext in _SCRIPT_EXTS and ext in _SCRIPT_EXTS)


def _is_python(text: str) -> bool:
    try:
        ast.parse(text)
    except (SyntaxError, ValueError):
        return False
    return True


def _strip_fences(text: str) -> str:
    """Remove leading/trailing markdown code fences."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    return text.strip()


def _write_summary_json(
    state: ProjectState,
    out: Path,
    file_map: dict[str, str],
    project_id: str,
    delivery: Any = None,
) -> None:
    """Write summary.json with full task list, outputs, and aggregate totals."""
    tasks_list = []
    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    scores: list[float] = []
    completed = failed = degraded = 0

    order = state.execution_order or list(state.results.keys())
    for task_id in order:
        result = state.results.get(task_id)
        task = state.tasks.get(task_id)
        if not result:
            continue

        total_cost += result.cost_usd
        total_input_tokens += result.tokens_used.get("input", 0)
        total_output_tokens += result.tokens_used.get("output", 0)
        if result.score > 0:
            scores.append(result.score)

        # Handle both enum and string status values
        s = result.status.value if hasattr(result.status, "value") else str(result.status)
        if s == "completed":
            completed += 1
        elif s == "failed":
            failed += 1
        else:
            degraded += 1

        tasks_list.append(
            {
                "task_id": task_id,
                "task_type": task.type.value if task else "unknown",
                "prompt": task.prompt if task else "",
                "status": s,
                "score": round(result.score, 4),
                "scored": was_scored(result),
                "stop_reason": result.metadata.get("stop_reason"),
                # The state database also keeps the code of each attempt.
                "requirement_checks": [
                    {
                        **{key: value for key, value in check.items() if key != "output"},
                        "delivered": check["output"] == result.output,
                    }
                    for check in result.metadata.get("requirement_checks") or []
                ],
                "model_used": (
                    result.model_used.value
                    if hasattr(result.model_used, "value")
                    else str(result.model_used)
                ),
                "reviewer_model": (
                    result.reviewer_model.value
                    if result.reviewer_model and hasattr(result.reviewer_model, "value")
                    else (str(result.reviewer_model) if result.reviewer_model else None)
                ),
                "iterations": result.iterations,
                "cost_usd": round(result.cost_usd, 6),
                "tokens_used": {
                    "input": result.tokens_used.get("input", 0),
                    "output": result.tokens_used.get("output", 0),
                },
                "phase_tokens": result.metadata.get("phase_tokens", {}),
                # None: there is no output that could have been checked.
                "deterministic_check_passed": (
                    result.deterministic_check_passed if (result.output or "").strip() else None
                ),
                "degraded_fallback_count": result.degraded_fallback_count,
                "attempt_history": [
                    {
                        "attempt_num": a.attempt_num,
                        "model_used": a.model_used,
                        "output_snippet": a.output_snippet,
                        "failure_reason": a.failure_reason,
                        "validators_failed": a.validators_failed,
                    }
                    for a in result.attempt_history
                ],
                "output_file": file_map.get(task_id, ""),
                "output": result.output,
            }
        )

    summary = {
        "project_id": project_id,
        "project_description": state.project_description,
        "success_criteria": state.success_criteria,
        "status": state.status.value if hasattr(state.status, "value") else str(state.status),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "delivery": delivery.to_dict() if delivery is not None else None,
        "budget": state.budget.to_dict(),
        "tasks": tasks_list,
        "totals": {
            "tasks_completed": completed,
            "tasks_failed": failed,
            "tasks_degraded": degraded,
            # The bill of the run: the tasks, and the planning before them.
            "total_cost_usd": round(max(total_cost, state.budget.spent_usd), 6),
            "tasks_cost_usd": round(total_cost, 6),
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "average_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
        },
    }

    dest = out / "summary.json"
    dest.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wrote summary.json")


def _write_app_readme(
    app_dir: Path,
    written: list[str],
    state: ProjectState,
    project_id: str,
) -> None:
    """Write app/README.md listing all extracted source files."""
    lines = [
        "# Extracted App Files",
        "",
        f"Auto-extracted from project: `{project_id}`  ",
        f"Source project: {state.project_description[:80]}  ",
        "",
        "## Files",
        "",
    ]
    for rel_path in sorted(written):
        lines.append(f"- `{rel_path}`")
    lines += [
        "",
        "> Generated by Code Extractor (Improvement 7).",
        "> Each file was parsed from named code blocks in LLM task outputs.",
        "",
    ]
    dest = app_dir / "README.md"
    dest.write_text("\n".join(lines), encoding="utf-8")
    logger.debug("Wrote app/README.md (%d files listed)", len(written))


def _detect_project_type(file_map: dict[str, str], out: Path) -> tuple[str, str]:
    """Detect project type from generated files and return (type_label, install_instructions).

    Returns:
        Tuple of (project_type_label, windows_install_instructions)
    """
    # Check for package.json (Node.js project)
    has_package_json = (out / "app" / "package.json").exists() or (out / "package.json").exists()
    has_html = any(".html" in f.lower() for f in file_map.values())
    has_js = any(".js" in f.lower() or ".ts" in f.lower() for f in file_map.values())
    has_css = any(".css" in f.lower() for f in file_map.values())
    has_py = any(".py" in f.lower() for f in file_map.values())

    # Detect specific frameworks
    is_nextjs = has_package_json and has_js and (out / "app" / "next.config.js").exists()
    is_react = has_package_json and has_js and (out / "app" / "vite.config").exists()

    if is_nextjs:
        return (
            "Full-Stack (Next.js + React)",
            """## 🚀 Quick Start (Windows)

### Prerequisites
- [Node.js 18+](https://nodejs.org/) (LTS recommended)

### 1. Install Dependencies
```powershell
cd app
npm install
```

### 2. Start Development Server
```powershell
npm run dev
```

### 3. Open in Browser
Navigate to: http://localhost:3000

---

## 📦 Build for Production
```powershell
npm run build
```

**Note:** This is a Node.js/Next.js project, not Python.""",
        )
    elif is_react:
        return (
            "Frontend (React + Vite)",
            """## 🚀 Quick Start (Windows)

### Prerequisites
- [Node.js 18+](https://nodejs.org/) (LTS recommended)

### 1. Install Dependencies
```powershell
cd app
npm install
```

### 2. Start Development Server
```powershell
npm run dev
```

### 3. Open in Browser
Navigate to: http://localhost:5173

---

## 📦 Build for Production
```powershell
npm run build
```

**Note:** This is a Node.js/React project, not Python.""",
        )
    elif has_package_json and has_js:
        return (
            "Frontend (JavaScript/Node.js)",
            """## 🚀 Quick Start (Windows)

### Prerequisites
- [Node.js 18+](https://nodejs.org/) (LTS recommended)

### 1. Install Dependencies
```powershell
cd app
npm install
```

### 2. Start Development Server
```powershell
npm start
# OR
npm run dev
```

---

**Note:** This is a Node.js project, not Python.""",
        )
    elif has_html and has_js and has_css and not has_package_json:
        return (
            "Frontend (HTML/CSS/JavaScript)",
            """## 🚀 Quick Start (Windows)

### Option 1: Direct Open
Double-click `index.html` in the app folder to open in browser.
If the page uses `import` or `export`, browsers need Option 2.

### Option 2: Local Server (Recommended)
```powershell
cd app

# Using Python
python -m http.server 8000

# Using Node.js
npx serve .
```

Then open: http://localhost:8000

---

**Note:** This is a vanilla HTML/CSS/JS project, not Python.""",
        )
    elif has_py:
        return (
            "Backend (Python)",
            r"""## 🚀 Quick Start (Windows)

### Prerequisites
- [Python 3.11+](https://python.org/downloads/)

### 1. Create Virtual Environment
```powershell
cd app
python -m venv venv
venv\Scripts\activate
```

### 2. Install Dependencies
```powershell
pip install -e .
```

### 3. Run the Application
```powershell
python main.py
```

---

**This IS a Python project.**""",
        )
    else:
        return (
            "Mixed/Unknown",
            """## 🚀 Quick Start (Windows)

### Check the app/ folder for specific installation instructions based on project type:

- **If you see `package.json`**: Run `npm install` then `npm start`
- **If you see `requirements.txt` or `pyproject.toml`**: Run `pip install -e .`
- **If you see `index.html`**: Open it directly in browser

---

**Note:** Check app/README.md for detailed instructions.""",
        )


def _write_readme(
    state: ProjectState,
    out: Path,
    file_map: dict[str, str],
    project_id: str,
    extracted_count: int = 0,
) -> None:
    """Write a human-readable README.md summarizing the project run."""
    b = state.budget
    budget_pct = (b.spent_usd / b.max_usd * 100) if b.max_usd > 0 else 0.0

    # Detect project type and get install instructions
    project_type, install_instructions = _detect_project_type(file_map, out)

    lines = [
        f"# Project: {state.project_description[:80]}",
        "",
        f"**Project Type**: {project_type}  ",
        f"**Project ID**: `{project_id}`  ",
        f"**Status**: `{state.status.value if hasattr(state.status, 'value') else str(state.status)}`  ",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
        f"**Budget used**: ${b.spent_usd:.4f} / ${b.max_usd} ({budget_pct:.1f}%)  ",
        f"**Time elapsed**: {b.elapsed_seconds:.1f}s  ",
        "",
        install_instructions,
        "",
        "## Success Criteria",
        "",
        state.success_criteria,
        "",
        "## Task Results",
        "",
        "| File | Task Type | Score | Model | Status |",
        "|------|-----------|-------|-------|--------|",
    ]

    order = state.execution_order or list(state.results.keys())
    for task_id in order:
        result = state.results.get(task_id)
        task = state.tasks.get(task_id)
        if not result:
            continue
        filename = file_map.get(task_id, task_id)
        task_type = task.type.value if task else "unknown"
        # Shorten model name for table readability
        model_value = (
            result.model_used.value
            if hasattr(result.model_used, "value")
            else str(result.model_used)
        )
        model_parts = model_value.split("-")
        model_display = "-".join(model_parts[:2])
        status_value = (
            result.status.value if hasattr(result.status, "value") else str(result.status)
        )
        status_icon = {"completed": "✅", "failed": "❌", "degraded": "⚠️"}.get(status_value, "~")
        lines.append(
            f"| `{filename}` | {task_type} | {result.score:.3f} "
            f"| {model_display} | {status_icon} {status_value} |"
        )

    lines += [
        "",
        "## Files Generated",
        "",
    ]
    for task_id, filename in file_map.items():
        task = state.tasks.get(task_id)
        desc = (task.prompt[:70].replace("\n", " ") + "...") if task else ""
        lines.append(f"- `{filename}` — {desc}")
    lines += [
        "- `summary.json` — Full machine-readable results (includes raw outputs)",
        "- `README.md` — This file",
        "",
        "## Project Structure",
        "",
        "### Output Directory",
        "",
        "```",
        f"{project_id or 'project'}/",
        "├── task_*.py/md/json       # Individual task outputs",
        "├── app/                     # Extracted application files",
        "│   ├── src/                 # Source code",
        "│   ├── tests/               # Test files",
        "│   └── README.md            # App-specific instructions",
        "├── summary.json             # Machine-readable results",
        "└── README.md                # This file",
        "```",
        "",
        "### Next Steps",
        "",
        "1. **Check the `app/` folder** for the generated application",
        "2. **Read `app/README.md`** for detailed setup instructions",
        "3. **Run the application** using the Quick Start guide above",
        "",
        "### Generated Files",
        "",
        "Each task output includes:",
        "- Source code (`.py`, `.js`, `.html`, etc.)",
        "- Documentation (`.md`)",
        "- Task metadata (score, model used, cost)",
        "",
        "**Note:** See `app/README.md` for complete project setup instructions specific to this application type.",
        "",
    ]

    if extracted_count > 0:
        lines += [
            "## Extracted App Files",
            "",
            f"The Code Extractor found **{extracted_count}** named source file(s) in the "
            "task outputs and wrote them to `app/`.  ",
            "See `app/README.md` for the full file list.",
            "",
        ]

    dest = out / "README.md"
    dest.write_text("\n".join(lines), encoding="utf-8")
    logger.info("Wrote README.md")
