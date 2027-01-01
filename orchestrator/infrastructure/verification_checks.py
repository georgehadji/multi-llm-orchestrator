"""
Verification check adapters — concrete shell-based check implementations.

WBS-1: test, lint, type, build, artifact, and security check adapters.

Each factory function returns a ``VerificationCheck`` compatible with
the application-layer ``VerificationGate``.  These live in infrastructure
because they execute shell commands — application code should never import
from this module directly.
"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import logging
import os
import re
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING, Any, Awaitable, Callable

if TYPE_CHECKING:
    from orchestrator.application.verification_gate import VerificationCheck

logger = logging.getLogger("orchestrator.infrastructure.verification_checks")

CheckFn = Callable[[str], Awaitable[tuple[bool, str]]]
"""Async function (artifact: str) -> (passed: bool, reason: str)."""


def strip_code_block(artifact: str) -> str:
    """If the artifact is wrapped in a markdown code block, extract the inner content."""
    text = artifact.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) > 1 and lines[0].startswith("```"):
            start_idx = 1
            end_idx = len(lines)
            if lines[-1].startswith("```"):
                end_idx = len(lines) - 1
            else:
                for i in range(len(lines) - 1, 0, -1):
                    if lines[i].startswith("```"):
                        end_idx = i
                        break
            return "\n".join(lines[start_idx:end_idx])
    return artifact


# Lines that mean Python and nothing else.
_ONLY_PYTHON = re.compile(
    r"^(?:(?:async\s+)?def\s+\w+\s*\(.*:\s*$|from\s+[\w.]+\s+import\s+[\w(*])", re.M
)
# A line that ends in "name {" or ") {", or a lone "end": Kotlin, Swift, Ruby, CSS and so on.
_OTHER_LANGUAGE = re.compile(r"[\w)]\s*\{\s*$|^\s*end\s*$", re.M)
# Lines that other languages share with Python, but prose and markup do not.
# The last one is an assignment cut off at the end of the answer.
_LIKELY_PYTHON = re.compile(
    r"^(?:(?:async\s+)?def\s+\w+\s*\(|"
    r"class\s+\w+\s*[:(]|"
    r"import\s+[\w.]+(?:\s+as\s+\w+)?\s*(?:#.*)?$|"
    r"print\(|"
    r"for\s+\w+(?:\s*,\s*\w+)*\s+in\s+[\w.]+[(\[:]|"
    r"[A-Za-z_][\w.\[\]'\"]*\s+=\s*\Z)",
    re.M,
)


def _python_source(artifact: str) -> str | None:
    """Return the source if the artifact is one Python module, valid or broken, else None."""
    source = strip_code_block(artifact)
    if not source.strip():
        return None
    fence = re.match(r"```([^\s:{]*)", artifact.strip())
    language = fence.group(1).lower() if fence else ""
    if language and not language.startswith("py") and not language.endswith(".py"):
        return None

    if source.lstrip()[0] in "{[":
        try:
            json.loads(source)
            return None
        except ValueError:
            pass
    try:
        compile(source, "<verify>", "exec")
        return source
    except (SyntaxError, ValueError):
        pass

    # It does not compile: broken Python, or not Python at all?
    if re.search(r"^\s*```", source, re.M):
        return None  # a document with several code blocks
    if language or _ONLY_PYTHON.search(source):
        return source
    if _OTHER_LANGUAGE.search(source):
        return None
    return source if _LIKELY_PYTHON.search(source) else None


def is_python_code(artifact: str) -> bool:
    """Tell whether the artifact is one Python module, valid or broken."""
    return _python_source(artifact) is not None


# ── Helpers ────────────────────────────────────────────────────────────────────


async def _run_command(
    command: list[str],
    cwd: str | None = None,
    timeout: float = 30.0,
    input_text: str | None = None,
) -> tuple[int, str, str]:
    """Run a command in a subprocess and return (returncode, stdout, stderr).

    All check adapters delegate to this to ensure consistent error handling,
    timeout, and logging.  Uses text=False and decodes manually for Windows compat.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *command,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            stdin=asyncio.subprocess.PIPE if input_text is not None else None,
        )  # nosec B603 — list args prevent shell injection; stdin is LLM artifact
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(input=input_text.encode("utf-8") if input_text is not None else None),
            timeout=timeout,
        )
        stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
        stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
        return proc.returncode or 0, stdout, stderr
    except asyncio.TimeoutError:
        logger.warning("Command timed out after %ss: %s", timeout, " ".join(command))
        try:
            proc.kill()
        except Exception:
            pass  # best-effort cleanup; proc may already be dead
        try:
            await asyncio.wait_for(proc.wait(), timeout=5.0)
        except asyncio.TimeoutError:
            logger.error("Subprocess %d refused to die after kill — continuing", proc.pid)
        return -1, "", f"TIMEOUT after {timeout}s"
    except FileNotFoundError:
        logger.warning("Command not found: %s", command[0])
        return -2, "", f"Command not found: {command[0]}"
    except Exception as exc:
        logger.error("Command failed unexpectedly: %s", exc)
        return -3, "", str(exc)


# ── Check Factories ────────────────────────────────────────────────────────────


def _make_syntax_check() -> VerificationCheck:
    """Check that Python code compiles (AST parse)."""

    async def _check(artifact: str) -> tuple[bool, str]:
        source = _python_source(artifact)
        if source is None:
            return True, ""
        try:
            compile(source, "<verify>", "exec")
            return True, ""
        except SyntaxError as exc:
            return False, f"SyntaxError: {exc.msg} (line {exc.lineno})"

    return make_check_adapter(name="syntax", run=_check, command="compile(<verify>)")


def _make_lint_check() -> VerificationCheck:
    """Check artifact with ruff (if available)."""

    async def _check(artifact: str) -> tuple[bool, str]:
        source = _python_source(artifact)
        if source is None:
            return True, ""
        returncode, stdout, stderr = await _run_command(
            [sys.executable, "-m", "ruff", "check", "--stdin-filename", "verify.py", "-"],
            input_text=source,
        )
        if returncode == 0:
            return True, ""
        if returncode == -2:
            return False, "ruff not installed"
        return False, stdout[:500] or stderr[:500]

    return make_check_adapter(
        name="lint", run=_check, command="ruff check --stdin-filename verify.py -"
    )


def _make_type_check() -> VerificationCheck:
    """Check artifact with mypy (if available)."""

    # Configurable timeout via ORCH_MYPY_TIMEOUT env var (default 30s)
    try:
        mypy_timeout = float(os.environ.get("ORCH_MYPY_TIMEOUT", "30.0"))
        if mypy_timeout <= 0 or mypy_timeout > 120:
            raise ValueError("out of bounds")
    except (ValueError, TypeError):
        mypy_timeout = 30.0
        logger.warning("Invalid ORCH_MYPY_TIMEOUT value, falling back to 30s")

    async def _check(artifact: str) -> tuple[bool, str]:
        source = _python_source(artifact)
        if source is None:
            return True, ""
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as f:
            f.write(source)
            tmp_path = f.name

        try:
            returncode, stdout, stderr = await _run_command(
                [sys.executable, "-m", "mypy", "--show-error-codes", tmp_path],
                timeout=mypy_timeout,
            )
            if returncode in (0, -2):  # 0 = clean, -2 = not found
                return returncode == 0, stdout[:500] if returncode != 0 else ""
            return False, stdout[:500] or stderr[:500]
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    return make_check_adapter(
        name="type_check", run=_check, command="mypy --show-error-codes <tempfile>"
    )


def _make_build_check() -> VerificationCheck:
    """Check artifact can be imported, which executes its import-level code.

    The import runs in the subprocess sandbox, without the user's API keys or
    home folder: the code was written by a model and nobody has read it yet.
    """
    from .sandboxes import SubprocessSandbox

    async def _check(artifact: str) -> tuple[bool, str]:
        source = _python_source(artifact)
        if source is None:
            return True, ""
        try:
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                (Path(td) / "_verify_target.py").write_text(source, encoding="utf-8")
                returncode, _, stderr = await SubprocessSandbox().exec(
                    [sys.executable, "-c", "import _verify_target"], cwd=Path(td), timeout_s=10.0
                )
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"
        if returncode == 0:
            return True, ""
        return False, stderr.strip().splitlines()[-1] if stderr.strip() else "Import failed"

    return make_check_adapter(name="build", run=_check, command="subprocess_import(<verify>)")


_CODE_BLOCK = re.compile(r"^[ \t]*```([^\n`]*)\n(.*?)(?:^[ \t]*```|\Z)", re.M | re.S)

_DANGEROUS_CALLS: dict[str, str] = {
    "subprocess.call": "subprocess without shell=False not enforced",
    "eval": "eval() can execute arbitrary code",
    "exec": "exec() can execute arbitrary code",
    "__import__": "dynamic import",
    "pickle.loads": "unsafe deserialization",
    "yaml.load": "unsafe YAML load (use safe_load)",
}


def _make_security_check() -> VerificationCheck:
    """Basic security scan: find calls to a few risky Python functions.

    Calls are read from the syntax tree, so text, comments and longer names such
    as ``retrieval(`` are not findings. Only Python is scanned. A full check would
    use bandit or a similar tool.
    """

    async def _check(artifact: str) -> tuple[bool, str]:
        source = _python_source(artifact)
        if source is not None:
            sources = [source]
        else:  # a document: scan each block that is Python or has no language
            sources = [
                textwrap.dedent(body)
                for language, body in _CODE_BLOCK.findall(artifact)
                if not language.strip() or "py" in language.lower()
            ]
        findings: list[str] = []
        for text in sources:
            try:
                tree = ast.parse(text)
            except (SyntaxError, ValueError):
                continue  # it cannot run; the syntax check reports a broken module
            for node in ast.walk(tree):
                if isinstance(node, ast.Call):
                    name = ast.unparse(node.func).removeprefix("builtins.")
                    if name in _DANGEROUS_CALLS:
                        findings.append(f"L{node.lineno}: {_DANGEROUS_CALLS[name]} ({name})")

        if findings:
            return False, "; ".join(findings[:5])
        return True, ""

    return make_check_adapter(name="security", run=_check, command="static-call-scan")


# ── VerificationCheckAdapter (factory for application-layer checks) ───────


def make_check_adapter(name: str, run: CheckFn, command: str | None = None) -> VerificationCheck:
    """Create an application-layer VerificationCheck from infrastructure code.

    This is the only bridge between infrastructure and application layers —
    it wraps a concrete check implementation into the CheckFn protocol
    expected by the verification gate.
    """
    from orchestrator.application.verification_gate import VerificationCheck

    return VerificationCheck(name=name, run=run, command=command)


# ── Test execution check (E-6) ──────────────────────────────────────────────


def _make_test_execution_check(
    runner=None, sandbox=None, timeout_s: float = 120.0
) -> VerificationCheck:
    """Create the WORKSPACE-scoped test-execution check (E-6).

    The check materializes nothing itself — it receives a pre-built
    ``Workspace`` (domain object) from the gate dispatch and executes the
    suite through the authoritative runner (F-6). A vacuous result (zero
    executed tests) is never a pass (D-7); collection errors are reported
    as infrastructure failures.

    Args:
        runner: Optional TestExecutorPort; defaults to the framework
            registry's pytest runner bound to the resolved sandbox.
        sandbox: Optional SandboxPort; defaults to the resolved tier.
        timeout_s: Suite timeout.

    Returns:
        A WORKSPACE-scoped VerificationCheck named ``test_execution``.
    """

    async def _check(artifact: str, workspace=None) -> tuple[bool, str]:
        if workspace is None:
            return False, "workspace required for test execution (E-6)"
        from ..domain.testing_models import TestStatus

        try:
            from .test_runners import get_runner

            effective_runner = runner
            if effective_runner is None:
                effective_runner = get_runner(workspace.framework, sandbox=sandbox)
            report = await effective_runner.run(workspace, timeout_s=timeout_s)
            # E-8: stamp structured metadata for the gate receipt.
            check.last_report = report  # type: ignore[attr-defined]
        except Exception as exc:
            return False, f"test execution failed: {exc}"

        if report.is_vacuous_result:
            return False, ("0 tests executed — a vacuous suite is never a pass (D-7)")
        if report.collection_errors:
            return False, "collection errors: " + "; ".join(report.collection_errors[:2])
        failed = sum(
            1 for o in report.outcomes if o.status in (TestStatus.FAILED, TestStatus.ERROR)
        )
        if not report.passed or failed:
            return False, f"{failed}/{report.executed} tests failed"
        return True, f"{report.executed} tests passed"

    from orchestrator.application.verification_gate import VerificationCheck
    from ..domain.testing_models import CheckScope

    check = VerificationCheck(
        name="test_execution",
        run=_check,
        command="sandboxed suite execution",
        scope=CheckScope.WORKSPACE,
    )
    return check


# ── Default Check Set ──────────────────────────────────────────────────────────


def default_checks() -> list[VerificationCheck]:
    """Return a list of all available check adapters.

    Lint and type checks are conditional on tool availability; syntax,
    build, security, and test-execution checks always work. The
    test-execution check is WORKSPACE-scoped: it emits NOT_RUN when no
    workspace is provided (E-6).
    """
    checks: list[VerificationCheck] = [
        _make_syntax_check(),
        _make_build_check(),
        _make_security_check(),
        _make_test_execution_check(),
    ]

    # ruff and mypy are development dependencies. Without the tool the check is
    # left out: a policy that requires it still fails, any other ignores it.
    for tool, make_check in (("ruff", _make_lint_check), ("mypy", _make_type_check)):
        if importlib.util.find_spec(tool) is None:
            logger.info("%s is not installed: its verification check is skipped", tool)
        else:
            checks.append(make_check())

    return checks
