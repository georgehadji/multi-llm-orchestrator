"""
VerificationGate — deterministic test/lint floor for the evaluator.
==================================================================

ENH-1 (Loop Engineering §V.C): "The evaluator should act, not just read."
WBS-1: structured outcomes, artifact hashes, execution receipts, policy support.

E-6 (Phase 2): Added CheckScope support — WORKSPACE-scoped checks receive
a Workspace object alongside the artifact string. This enables test execution
to be wired into the gate without breaking the artifact-only contract for
existing callers (backward compatible by default).
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any, Awaitable, Callable, cast

from ..domain.testing_models import CheckScope, Workspace
from ..domain import verification
from ..domain.verification import CheckOutcome, ExecutionReceipt, VerificationPolicy

logger = logging.getLogger("orchestrator.application.verification_gate")


# ── Types ─────────────────────────────────────────────────────────────────────

CheckFn = Callable[[str], Awaitable[tuple[bool, str]]]
"""Async function (artifact: str) -> (passed: bool, reason: str)."""

WorkspaceCheckFn = Callable[[str, Workspace], Awaitable[tuple[bool, str]]]
"""Async function (artifact: str, workspace: Workspace) -> (passed, reason).

Used by WORKSPACE-scoped checks, which need the materialized tree.
"""


@dataclass
class VerificationCheck:
    """A single named check in the gate."""

    name: str
    run: CheckFn | WorkspaceCheckFn
    command: str | None = None
    """Optional shell command or label for audit receipts."""
    scope: CheckScope = CheckScope.ARTIFACT
    """Scope of the check — ARTIFACT (default) or WORKSPACE (needs materialized tree)."""
    python_only: bool = False
    """True for a check that reads the artifact as Python. It skips every other kind of file."""


@dataclass
class GateResult:
    """Outcome of running all checks in a VerificationGate.

    Attributes:
        checks:        name → passed (bool) — backward compatible.
        reasons:       name → failure reason (only failures populated).
        score:         floor-capped score; callers use this when gate failed.
        receipts:      structured execution receipts (WBS-1).
        artifact_hash: SHA-256 hex digest of the artifact (WBS-1).
        policy:        The policy used (if any) for this run.
    """

    checks: dict[str, bool] = field(default_factory=dict)
    reasons: dict[str, str] = field(default_factory=dict)
    score: float = 1.0
    receipts: list[ExecutionReceipt] = field(default_factory=list)
    artifact_hash: str | None = None
    policy: VerificationPolicy | None = None
    non_blocking: set[str] = field(default_factory=set)
    """Checks that are reported but cannot fail the gate."""

    @property
    def passed(self) -> bool:
        """Every check that can veto passed."""
        return all(ok for name, ok in self.checks.items() if name not in self.non_blocking)

    @property
    def failure_summary(self) -> dict[str, str]:
        """Return {check_name: reason} for every failed or blocked check."""
        return {
            r.check_name: r.reason or ""
            for r in self.receipts
            if r.outcome in (CheckOutcome.FAILED, CheckOutcome.BLOCKED)
        }

    @property
    def status_summary(self) -> str:
        """Human-readable one-liner of gate outcomes."""
        parts: list[str] = []
        for r in self.receipts:
            tag = {
                CheckOutcome.PASSED: "[OK]",
                CheckOutcome.FAILED: "[FAIL]",
                CheckOutcome.BLOCKED: "[X]",
                CheckOutcome.NOT_RUN: "[-]",
            }.get(r.outcome, "[?]")
            parts.append(f"{tag} {r.check_name}: {r.outcome.value}")
        return ", ".join(parts) if parts else "(no checks)"


# ── Helpers ────────────────────────────────────────────────────────────────────


def compute_artifact_hash(artifact: str) -> str:
    """Return SHA-256 hex digest of artifact content."""
    return hashlib.sha256(artifact.encode("utf-8")).hexdigest()


# ── Gate ─────────────────────────────────────────────────────────────────────


class VerificationGate:
    """Chain-of-responsibility: runs all checks, collects failures, sets floor.

    Usage:
        gate = VerificationGate(checks=[lint_check, test_check])
        result = await gate.run(artifact_text)
        if not result.passed:
            # skip LLM evaluation — artifact is demonstrably broken
            return capped_report(result.score)
    """

    FAIL_SCORE_FLOOR: float = verification.FAIL_SCORE_FLOOR

    def __init__(
        self,
        checks: list[VerificationCheck] | None = None,
        policy: VerificationPolicy | None = None,
    ) -> None:
        self._checks = checks or []
        self._policy = policy

    async def run(
        self,
        artifact: str,
        policy: VerificationPolicy | None = None,
        workspace: Workspace | None = None,
        *,
        non_blocking: set[str] | None = None,
        target_path: str = "",
    ) -> GateResult:
        """Run all checks against *artifact*; return aggregated GateResult.

        All checks run regardless of early failures so the caller sees every
        problem in one pass.

        WORKSPACE-scoped checks only execute when *workspace* is provided.
        When workspace is None, WORKSPACE-scoped checks emit NOT_RUN receipts
        to preserve backward compatibility with artifact-only callers.

        Args:
            artifact:   The text/code to verify.
            policy:     Optional override policy.
            workspace:  Optional materialized Workspace for WORKSPACE-scoped checks.
            non_blocking: Names of checks whose failure is recorded in the
                receipts but excluded from the score computation (E-6 shadow
                mode: the check runs and its outcome is visible, but it does
                not floor the score yet).
            target_path: The file the artifact is for, when known.

        Returns:
            GateResult with backward-compat checks/reasons/score plus
            structured receipts.
        """
        effective_policy = policy or self._policy
        artifact_hash = compute_artifact_hash(artifact)

        passed_map: dict[str, bool] = {}
        reasons: dict[str, str] = {}
        receipts: list[ExecutionReceipt] = []

        # Build a set of check names we have registered
        registered_names = {c.name for c in self._checks}
        non_blocking = set(non_blocking or ())
        if effective_policy:
            # The policy names the checks that veto; a recommended one is advice.
            non_blocking |= set(effective_policy.checks) - effective_policy.required_checks

        suffix = PurePosixPath(target_path).suffix.lower()
        other_file = suffix not in ("", ".py", ".pyi")

        # First, run all registered checks
        for check in self._checks:
            if check.python_only and other_file:
                passed_map[check.name] = True  # not failed, just not applicable
                receipts.append(
                    ExecutionReceipt(
                        check_name=check.name,
                        outcome=CheckOutcome.NOT_RUN,
                        reason=f"{target_path} is not a Python file",
                        artifact_hash=artifact_hash,
                        command=check.command,
                    )
                )
                continue
            # Skip WORKSPACE-scoped checks when no workspace is provided
            if check.scope == CheckScope.WORKSPACE and workspace is None:
                passed_map[check.name] = True  # not failed, just not applicable
                receipts.append(
                    ExecutionReceipt(
                        check_name=check.name,
                        outcome=CheckOutcome.NOT_RUN,
                        reason="workspace not provided for WORKSPACE-scoped check",
                        artifact_hash=artifact_hash,
                        command=check.command,
                    )
                )
                continue

            start = time.monotonic()
            duration: float | None = None
            try:
                if check.scope == CheckScope.WORKSPACE:
                    ok, reason = await cast("WorkspaceCheckFn", check.run)(artifact, workspace)
                else:
                    ok, reason = await cast("CheckFn", check.run)(artifact)
                duration = (time.monotonic() - start) * 1000
                passed_map[check.name] = ok
                if not ok:
                    reasons[check.name] = reason
                    logger.warning("VerificationGate: check '%s' FAILED — %s", check.name, reason)
                else:
                    logger.debug("VerificationGate: check '%s' passed", check.name)

                outcome = CheckOutcome.PASSED if ok else CheckOutcome.FAILED
                # E-8: checks may stamp structured metadata (isolation,
                # executed counts, mutation score, flake count) via a
                # ``last_report`` attribute on the check object.
                last_report = getattr(check, "last_report", None)
                isolation_val = None
                executed_val = None
                mutation_val = None
                flaky_val = None
                if last_report is not None:
                    iso = getattr(last_report, "isolation", None)
                    if iso is not None:
                        isolation_val = iso.value if hasattr(iso, "value") else str(iso)
                    executed_val = getattr(last_report, "executed", None)
                    mutation_val = getattr(last_report, "mutation_score", None)
                    flaky_val = len(getattr(last_report, "flaky_node_ids", ()) or ())
                receipts.append(
                    ExecutionReceipt(
                        check_name=check.name,
                        outcome=outcome,
                        reason=reason or None,
                        duration_ms=duration,
                        artifact_hash=artifact_hash,
                        command=check.command,
                        isolation=isolation_val,
                        executed=executed_val,
                        mutation_score=mutation_val,
                        flaky_count=flaky_val,
                    )
                )
            except Exception as exc:
                duration = (time.monotonic() - start) * 1000
                passed_map[check.name] = False
                reasons[check.name] = f"check raised: {exc}"
                logger.error(
                    "VerificationGate: check '%s' raised unexpectedly: %s",
                    check.name,
                    exc,
                    exc_info=True,
                )
                receipts.append(
                    ExecutionReceipt(
                        check_name=check.name,
                        outcome=CheckOutcome.BLOCKED,
                        reason=str(exc),
                        duration_ms=duration,
                        artifact_hash=artifact_hash,
                        command=check.command,
                    )
                )

        # Add NOT_RUN receipts for policy-mandated checks with no registered checker
        if effective_policy:
            for check_name in effective_policy.required_checks:
                if check_name not in registered_names:
                    passed_map[check_name] = False
                    reasons.setdefault(check_name, "no checker registered")
                    receipts.append(
                        ExecutionReceipt(
                            check_name=check_name,
                            outcome=CheckOutcome.NOT_RUN,
                            reason="no checker registered for required check",
                            artifact_hash=artifact_hash,
                        )
                    )

        result = GateResult(
            checks=passed_map,
            reasons=reasons,
            receipts=receipts,
            artifact_hash=artifact_hash,
            policy=effective_policy,
            non_blocking=non_blocking,
        )
        result.score = 1.0 if result.passed else self.FAIL_SCORE_FLOOR
        return result

    @classmethod
    def default(cls) -> "VerificationGate":
        """Return a gate with no checks (safe default, opt-in checks via ORCH_VERIFY_ACTS).

        Checks are added by callers that have access to the sandbox/bash-guard layer.
        The gate itself is always present; it is the checks that are optional.
        """
        return cls(checks=[])
