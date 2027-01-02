"""
CLI Helper Utilities — extracted from orchestrator/cli.py
===========================================================
Phase 5 Strangler Fig extraction: small standalone functions
used by the CLI dispatch layer.

safe_print, _print_results, _default_output_dir, setup_logging,
_build_tracing_cfg, _resolve_task_paths.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ..domain.task_outcome import was_scored, why_stopped


def safe_print(msg: str, **kwargs: Any) -> None:
    """Print message with UTF-8 to ASCII fallback for restricted terminals."""
    try:
        print(msg, **kwargs)
    except UnicodeEncodeError:
        # Fallback for Windows consoles (cp1252, cp1253, etc.)
        replacements = {
            "✅": "[OK]",
            "❌": "[FAIL]",
            "⚠️": "[WARN]",
            "ℹ️": "[INFO]",
            "🚀": "[START]",
            "📁": "[DIR]",
            "📊": "[STATS]",
            "✓": "v",
            "✗": "x",
            "█": "#",
            "░": ".",
        }
        safe_msg = msg
        for char, repl in replacements.items():
            safe_msg = safe_msg.replace(char, repl)
        safe_msg = safe_msg.encode("ascii", "ignore").decode("ascii")
        try:
            print(safe_msg, **kwargs)
        except Exception:
            pass


def _default_output_dir(project_id: str | None, description: str = "") -> str:
    """
    Build a default output path when --output-dir is not supplied.

    Precedence:
    1. If project_id is set → ./outputs/<project_id>
    2. If description is provided → ./outputs/<slugified-description>
    3. Otherwise → ./outputs/app_<timestamp>

    The directory is created by write_output_dir, not here.
    """
    if project_id:
        return str(Path("outputs") / project_id)
    if description:
        import hashlib
        import re

        slug = re.sub(r"[^a-z0-9]+", "-", description.lower()).strip("-")
        words = slug.split("-")
        trimmed = "-".join(words[:5])[:50].rstrip("-")
        if trimmed and trimmed != "-".join(description.lower().split()):
            # Something was left out: keep apart what differs only in that.
            trimmed += "-" + hashlib.sha256(description.encode("utf-8")).hexdigest()[:8]
        if trimmed:
            return str(Path("outputs") / trimmed)
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(Path("outputs") / f"app_{timestamp}")


def setup_logging(verbose: bool = False, suppress_cache: bool = True) -> None:
    """Configure logging for the CLI."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )
    # Mask secrets (API keys, tokens) in every log record — this is the actual
    # live CLI logging path; log_config.py's own SecretsFilter wiring (hunt T8)
    # never runs since nothing calls configure_logging() (hunt T16).
    from ..generators.secrets_manager import SecretsFilter

    for handler in logging.getLogger().handlers:
        handler.addFilter(SecretsFilter())
    if suppress_cache and not verbose:
        try:
            from ..output_organizer import suppress_cache_messages

            suppress_cache_messages()  # type: ignore[no-untyped-call]
        except ImportError:
            pass


def _build_tracing_cfg(args: Any) -> Any:
    """Return a TracingConfig when --tracing is set, otherwise None."""
    try:
        from ..tracing import TracingConfig
    except ImportError:
        return None
    if getattr(args, "tracing", False):
        return TracingConfig(
            enabled=True,
            export_endpoint=getattr(args, "otlp_endpoint", "") or "",
        )
    return None


def _rest(state: Any, tasks_usd: float) -> float:
    """What the run spent outside its tasks."""
    return max(0.0, float(state.budget.spent_usd) - tasks_usd)


def _print_results(state: Any, orch: Any = None) -> None:
    """Print execution summary for a completed project."""
    print("\n" + "=" * 60)
    print(f"STATUS: {state.status.value}")
    print(f"Budget spent: ${state.budget.spent_usd:.4f} / ${state.budget.max_usd}")
    print(f"Time elapsed: {state.budget.elapsed_seconds:.1f}s / {state.budget.max_time_seconds}s")
    print("-" * 60)

    for tid, result in state.results.items():
        emoji = (
            "OK"
            if result.status.value == "completed"
            else "FAIL" if result.status.value == "failed" else "~"
        )
        safe_print(
            f"  {emoji} {tid}: "
            f"score={f'{result.score:.3f}' if was_scored(result) else 'none'} "
            f"[{result.model_used.value}] "
            f"iters={result.iterations} "
            f"cost=${result.cost_usd:.4f}"
            + (f" ({why_stopped(result)})" if result.status.value == "failed" else "")
        )

    tasks_usd = sum(result.cost_usd for result in state.results.values())
    print(f"  Planning and other calls outside the tasks: ${_rest(state, tasks_usd):.4f}")
    degraded = sum(r.status.value == "degraded" for r in state.results.values())
    if degraded:
        print(f"  {degraded} of {len(state.results)} tasks scored below their target")
    failed = sum(r.status.value == "failed" for r in state.results.values())
    if failed:
        print(f"  {failed} of {len(state.results)} tasks failed")
    print("=" * 60)

    if orch is not None and hasattr(orch, "meta_v2") and orch.meta_v2:
        try:
            from ..meta_integration import get_meta_status

            meta_status = get_meta_status(orch.meta_v2)
            print("\n--- META-OPTIMIZATION STATUS ---")
            print(f"  Enabled: {meta_status.get('enabled', False)}")
            print(f"  Optimizations run: {meta_status.get('optimization_count', 0)}")
            if "archive_stats" in meta_status:
                print(
                    f"  Projects in archive: {meta_status['archive_stats'].get('total_projects', 0)}"
                )
                print(
                    f"  Total executions: {meta_status['archive_stats'].get('total_executions', 0)}"
                )
        except ImportError:
            pass


def _resolve_task_paths(task_paths: dict[str, str], state: Any) -> dict[str, str]:
    """
    Resolve a task_paths dict from the YAML file into a {task_id: target_path} mapping.

    Keys may be:
    - 1-based integer index ("1", "2", ...) → resolved against execution_order
    - Exact task_id string ("task_001", ...) → used as-is
    """
    if not task_paths:
        return {}
    order = state.execution_order or list(state.results.keys())
    resolved: dict[str, str] = {}
    for key, target in task_paths.items():
        try:
            idx = int(key) - 1
            if 0 <= idx < len(order):
                resolved[order[idx]] = target
            else:
                resolved[key] = target
        except ValueError:
            resolved[key] = target
    return resolved
