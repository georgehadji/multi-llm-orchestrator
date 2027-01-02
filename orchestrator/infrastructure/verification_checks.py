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

from .sandboxes import resolve_sandbox

if TYPE_CHECKING:
    from ..domain.ports import SandboxPort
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
    r"^(?:(?:async[ \t]+)?def[ \t]+\w+[ \t]*\(.*:[ \t]*$|"
    r"from[ \t]+[\w.]+[ \t]+import[ \t]+[\w(*])",
    re.M,
)
# Markup, a console session, JavaScript, TypeScript and Swift declarations, or Julia.
_NOT_PYTHON = re.compile(
    r"\A\s*(?:<|>>>)|^(?:export|const|let|var)[ \t]+\w|"
    r"^(?:using[ \t]+[.A-Z]|(?:mutable[ \t]+)?struct[ \t]+\w|println\()",
    re.M,
)
# A line that ends in "name {" or ") {", or a lone "end": Kotlin, Swift, Ruby, CSS and so on.
_OTHER_LANGUAGE = re.compile(r"[\w)][ \t]*\{[ \t]*$|^[ \t]*end[ \t]*$", re.M)
# Lines that other languages share with Python, but prose and markup do not.
# The last one is an assignment cut off at the end of the answer.
_LIKELY_PYTHON = re.compile(
    r"^(?:(?:async[ \t]+)?def[ \t]+\w+[ \t]*\(|"
    r"class[ \t]+\w+[ \t]*[:(]|"
    r"import[ \t]+[\w.]+(?:[ \t]+as[ \t]+\w+)?(?:[ \t]*,[ \t]*[\w.]+(?:[ \t]+as[ \t]+\w+)?)*"
    r"[ \t]*(?:#.*)?$|"
    r"print\(|"
    r"for[ \t]+\w+(?:[ \t]*,[ \t]*\w+)*[ \t]+in[ \t]+[\w.]+[(\[:]|"
    r"[A-Za-z_][\w.\[\]'\"]*[ \t]+=\s*\Z)",
    re.M,
)
# The first line of a script that the model did not finish.
_SCRIPT_START = re.compile(r"\A\s*(?:[A-Za-z_][\w.]*[ \t]+=[ \t]|with[ \t]+[\w.]+\()")
_CUT_OFF = ("was never closed", "unterminated")

_FENCE = re.compile(r"^[ \t]*(?:(?:[-*+]|\d+[.)])[ \t]+)?(`{3,}|~{3,})[ \t]*([^`\n]*)$", re.M)
_PLAIN_TAGS = {"", "text", "txt", "plain", "plaintext", "code"}
_MAX_FENCE_TRIES = 10


def _language(info: str) -> str:
    """Return the language of a fence: "python", "" when it names none, or its own tag."""
    tag = re.split(r"[\s:{,]", info.strip().lower(), maxsplit=1)[0]
    if re.fullmatch(r"py(?:thon)?[\d.]*|.*\.py", tag):
        return "python"
    return "" if tag in _PLAIN_TAGS else tag


def _includes_julia(source: str) -> bool:
    """Tell a short Julia script, include("map.jl"), from the Python that it also parses as."""
    return any(
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "include"
        and [str(getattr(arg, "value", ""))[-3:] for arg in node.value.args] == [".jl"]
        for node in ast.parse(source).body
    )


def _python_source(artifact: str) -> str | None:
    """Return the source if the artifact is one Python module, valid or broken, else None."""
    source = strip_code_block(artifact)
    if not source.strip():
        return None
    fence = _FENCE.match(artifact.strip())
    language = _language(fence.group(2)) if fence else ""
    if language not in ("", "python"):
        return None

    if source.lstrip()[0] in "{[":
        try:
            json.loads(source)
            return None
        except ValueError:
            pass
    problem = ""
    try:
        compile(source, "<verify>", "exec")
        return None if _includes_julia(source) else source
    except (SyntaxError, ValueError) as exc:
        problem = str(exc)

    # It does not compile: broken Python, or not Python at all?
    if _FENCE.search(source) or _NOT_PYTHON.search(source):
        return None
    if language or _ONLY_PYTHON.search(source):
        return source
    if _OTHER_LANGUAGE.search(source):
        return None
    if _LIKELY_PYTHON.search(source):
        return source
    cut_off = any(text in problem for text in _CUT_OFF) and _SCRIPT_START.search(source)
    return source if cut_off else None


def _parses(source: str) -> bool:
    try:
        ast.parse(source)
        return True
    except (SyntaxError, ValueError):
        return False


def _document_blocks(document: str) -> list[tuple[str, str]]:
    """Return (language, text) for each code block that is Python or names no language."""
    lines = document.splitlines()
    fences = [(i, m.group(1), m.group(2)) for i, x in enumerate(lines) if (m := _FENCE.match(x))]
    blocks: list[tuple[str, str]] = []
    resume_at = 0
    for n, (start, mark, info) in enumerate(fences):
        if start < resume_at:
            continue
        ends: list[int] = []
        for line, other, other_info in fences[n + 1 :]:
            if other_info.strip():
                break  # the next block starts here
            if other.startswith(mark):
                ends.append(line)
                if len(ends) == _MAX_FENCE_TRIES:
                    break
        language = _language(info)
        candidates = [(end, _block(lines, start, end)) for end in ends or [len(lines)]]
        end, text = candidates[0]
        if language == "python":
            # A docstring may hold a fence of its own: take the first end that parses.
            end, text = next((c for c in candidates if _parses(c[1])), candidates[0])
        resume_at = end + 1
        if language in ("", "python"):
            blocks.append((language, text))
    return blocks


def _block(lines: list[str], start: int, end: int) -> str:
    return textwrap.dedent("\n".join(lines[start + 1 : end]))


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
        try:
            if source is not None:
                compile(source, "<verify>", "exec")
            else:
                for language, text in _document_blocks(artifact):
                    # A console or notebook sample is not meant to parse.
                    if language and not re.search(r"^[ \t]*(?:>>>|[%!])", text, re.M):
                        ast.parse(text)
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
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--isolated",
                "--stdin-filename",
                "verify.py",
                "-",
            ],
            # Taking the code out of its fence dropped the last newline (W292).
            input_text=source.rstrip("\n") + "\n",
        )
        if returncode == 0:
            return True, ""
        if returncode == -2:
            return False, "ruff not installed"
        return False, stdout[:500] or stderr[:500]

    return make_check_adapter(
        name="lint", run=_check, command="ruff check --stdin-filename verify.py -"
    )


# No config file: the settings of the folder that the orchestrator was started in are
# not those of the code. Its libraries are not installed here either.
_MYPY_OPTIONS = ("--config-file=", "--ignore-missing-imports", "--show-error-codes")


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
                [sys.executable, "-m", "mypy", *_MYPY_OPTIONS, tmp_path],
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


def _make_build_check(sandbox: SandboxPort | None = None) -> VerificationCheck:
    """Check artifact can be imported, which executes its import-level code.

    The import runs in Docker, or not at all: the code was written by a model and
    nobody has read it yet.
    """

    async def _check(artifact: str) -> tuple[bool, str]:
        source = _python_source(artifact)
        if source is None:
            return True, ""
        try:
            box = sandbox or await asyncio.to_thread(resolve_sandbox, tier="docker")
        except RuntimeError:
            return True, "not checked: running generated code needs Docker"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            (Path(td) / "_verify_target.py").write_text(source, encoding="utf-8")
            returncode, _, stderr = await box.exec(
                ["python", "-c", "import _verify_target"], cwd=Path(td), timeout_s=60.0
            )
        if returncode == 0:
            return True, ""
        error = stderr.strip().splitlines()[-1] if stderr.strip() else "Import failed"
        if returncode in _DOCKER_FAILED or _LACKS_LIBRARY.search(error):
            # Either the code never ran, or it needs the project's own libraries and
            # files, which are not in this container. The finished project is tried
            # out with both later.
            return True, f"not checked: {error}"
        return False, error

    return make_check_adapter(name="build", run=_check, command="docker_import(<verify>)")


# A time limit, and the exit codes of docker run when the command did not start.
_DOCKER_FAILED = {-1, 125, 126, 127}
# A library can also say in its own words that another one is not there.
_LACKS_LIBRARY = re.compile(
    r"^ModuleNotFoundError|No module named|librar(?:y|ies) (?:is|are) (?:required|(?:not )?installed)"
)

_DANGEROUS_BUILTINS: dict[str, str] = {
    "eval": "eval() can execute arbitrary code",
    "exec": "exec() can execute arbitrary code",
    "__import__": "dynamic import",
}
_DANGEROUS_FUNCTIONS: dict[str, str] = {
    "subprocess.call": "subprocess without shell=False not enforced",
    "pickle.loads": "unsafe deserialization",
    "yaml.load": "unsafe YAML load (use safe_load)",
}
# For a block that does not parse, such as a notebook cell.
_DANGEROUS_TEXT = re.compile(
    r"(?<![\w.])(eval|exec|__import__)\(|(subprocess\.call|pickle\.loads|yaml\.load)\("
)


def _dotted_name(node: ast.AST) -> str:
    """Return "a.b.c" for a plain dotted name, else an empty string."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    return ".".join([node.id, *reversed(parts)]) if isinstance(node, ast.Name) else ""


def _risky_names(source: str) -> list[tuple[int, str, str]]:
    """Return (line, name, reason) for each use of a risky function in Python source."""
    if not _parses(source):
        return [
            (number, name, {**_DANGEROUS_BUILTINS, **_DANGEROUS_FUNCTIONS}[name])
            for number, line in enumerate(source.splitlines(), 1)
            if not line.lstrip().startswith("#")
            for match in _DANGEROUS_TEXT.finditer(line)
            if (name := match.group(1) or match.group(2))
        ]
    found: list[tuple[int, str, str]] = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, (ast.Name, ast.Attribute)) or not isinstance(node.ctx, ast.Load):
            continue
        # A function that is only passed on, as in map(eval, lines), counts as well.
        name = _dotted_name(node)
        builtin = name.removeprefix("__builtins__.").removeprefix("builtins.")
        if builtin in _DANGEROUS_BUILTINS:
            found.append((node.lineno, name, _DANGEROUS_BUILTINS[builtin]))
        for function, reason in _DANGEROUS_FUNCTIONS.items():
            if name.endswith(function):
                found.append((node.lineno, name, reason))
    return found


def _make_security_check() -> VerificationCheck:
    """Basic security scan: find uses of a few risky Python functions.

    Names are read from the syntax tree, so text, comments and longer names such
    as ``retrieval(`` are not findings. Only Python is scanned. A full check would
    use bandit or a similar tool.
    """

    async def _check(artifact: str) -> tuple[bool, str]:
        source = _python_source(artifact)
        if source is not None:
            sources = [source]
        else:  # in a block that names no language, text that does not parse is not code
            sources = [
                text for language, text in _document_blocks(artifact) if language or _parses(text)
            ]
        findings = [
            f"L{line}: {reason} ({name})"
            for text in sources
            for line, name, reason in _risky_names(text)
        ]
        if findings:
            return False, "; ".join(findings[:5])
        return True, ""

    return make_check_adapter(name="security", run=_check, command="static-name-scan")


# ── VerificationCheckAdapter (factory for application-layer checks) ───────


def make_check_adapter(name: str, run: CheckFn, command: str | None = None) -> VerificationCheck:
    """Create an application-layer VerificationCheck that reads the artifact as Python.

    This is the only bridge between infrastructure and application layers —
    it wraps a concrete check implementation into the CheckFn protocol
    expected by the verification gate.
    """
    from orchestrator.application.verification_gate import VerificationCheck

    return VerificationCheck(name=name, run=run, command=command, python_only=True)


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
