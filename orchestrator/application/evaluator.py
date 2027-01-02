"""
EvaluatorService — LLM-based task output scoring.
==================================================
Fully extracted from engine.py._evaluate() and engine.py._parse_score().

Part of Application Layer (Phase 4) — Canonical location.

Responsibilities:
  - Score once; ask again only when a second opinion can change the decision
  - Normalise raw LLM score text -> float in [0.0, 1.0]
  - Charge evaluation cost to budget

Dependencies injected at construction; no reference back to Orchestrator.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import TYPE_CHECKING, Any, Callable

from ..domain.verification import DeterministicResult
from ..domain.ports import LLMClient, TelemetryPort, TracingPort
from ..budget import Budget
from .budgeted_client import BudgetedClient
from .project_layout import in_plan
from ..operations.feedback import CritiqueItem, CritiqueReport, CritiqueSeverity
from ..models import Model, Task, TaskType
from ..resilience import ResiliencePolicy as _ResiliencePolicy

if TYPE_CHECKING:
    from ..domain.testing_models import Workspace
    from .verification_gate import VerificationGate

logger = logging.getLogger("orchestrator.services.evaluator")

# The answer is a score and the issues behind it; 300 cut the issues off.
_SCORE_MAX_TOKENS = 1500
# When a model gives no score, the next one in the list is asked.
_MAX_SCORERS = 2
# A score this near the threshold is asked for again: two scores of one text differ by about
# as much. Further away, a second score costs the same and decides nothing.
_CLOSE_CALL = 0.05


def _project_note(task: Task) -> str:
    """Tell the scorer about the files that it does not see."""
    if not in_plan(task):
        return ""
    return (
        f"The output is one file of a project: {task.target_path}. Judge that file only. The "
        "other files listed here are written separately, so importing them is right, and "
        f"what they do is not missing here.\n{task.context}\n"
    )


class EvaluatorService:
    """
    Stateless LLM evaluator.

    Args:
        client:         Unified LLM client (already circuit-broken in api_clients).
        budget:         Per-run budget; evaluation calls are charged here.
        get_models_fn:  Callable (TaskType) -> list[Model] — returns ordered
                        model list for a given task type. Provided by engine's
                        _get_available_models.
        consistency_runs:   Scoring runs for a close call (default 2); otherwise one.
        consistency_delta:  Max allowed delta between runs before using the lower
                            score (default 0.05).
        write_reserve:      Says whether scoring leaves enough budget to write the rest.
    """

    _SYSTEM_PROMPT = (
        "Adversarial code reviewer. "
        "ASSUME this output is BROKEN until proven otherwise. "
        "Do NOT praise. Find what fails. "
        "Score 0.0 for clearly broken code; reserve 0.8+ only when everything works correctly."
    )

    def __init__(
        self,
        client: LLMClient,
        budget: Budget,
        get_models_fn: Callable[[TaskType], list[Model]],
        consistency_runs: int = 2,
        consistency_delta: float = 0.05,
        tracer: TracingPort | None = None,
        telemetry: TelemetryPort | None = None,
        verification_gate: "VerificationGate | None" = None,
        gate_non_blocking: set[str] | None = None,
        write_reserve: Any = None,
    ) -> None:
        # Charges the budget, and refuses a call that could pass the cap.
        self._client = BudgetedClient(client, budget, "evaluation")
        self._write_reserve = write_reserve
        self._get_models = get_models_fn
        self._consistency_runs = consistency_runs
        self._consistency_delta = consistency_delta
        self._tracer = tracer
        self._telemetry = telemetry
        self._gate = verification_gate
        # E-6 shadow mode: names of checks that run and record receipts but
        # do not floor the score (ORCH_TEST_GATE=shadow).
        self._gate_non_blocking = gate_non_blocking or set()

    # -- Public interface ----------------------------------------------------

    async def evaluate(
        self,
        task: Task,
        output: str,
        policy: _ResiliencePolicy | None = None,
        workspace: Workspace | None = None,
    ) -> CritiqueReport:
        """
        Score output against task using self-consistency evaluation.

        Returns a CritiqueReport with score (0.0-1.0) and structured critique items.
        Falls back to score 0.5 if no evaluation models are available or all runs fail.

        Args:
            task: The task being evaluated.
            output: Generated artifact text.
            policy: Optional resilience policy.
            workspace: Optional materialized Workspace (E-6) — enables the
                WORKSPACE-scoped test_execution gate check. Passed through
                when the task carries one.
        """
        if self._tracer is not None:
            with self._tracer.trace(
                "evaluator.evaluate",
                {"task_id": task.id, "task_type": task.type.value},
            ) as span:
                report = await self._evaluate_inner(task, output, policy, workspace)
                span.set_attribute("eval.score", report.score)
                return report
        return await self._evaluate_inner(task, output, policy, workspace)

    async def _evaluate_inner(
        self,
        task: Task,
        output: str,
        policy: _ResiliencePolicy | None = None,
        workspace: Workspace | None = None,
    ) -> CritiqueReport:
        target_path = getattr(task, "target_path", "") or ""
        # Deterministic gate runs first — hard veto before any LLM opinion.
        gate_result = None
        if self._gate is not None:
            gate_result = await self._gate.run(
                output,
                workspace=workspace,
                non_blocking=self._gate_non_blocking,
                target_path=target_path,
            )
            if not gate_result.passed:
                from .verification_gate import VerificationGate

                logger.warning(
                    "  %s: VerificationGate FAILED — deterministic floor applied "
                    "(score=%.2f). Failures: %s",
                    task.id,
                    VerificationGate.FAIL_SCORE_FLOOR,
                    gate_result.reasons,
                )
                return CritiqueReport(
                    task_id=task.id,
                    score=VerificationGate.FAIL_SCORE_FLOOR,
                    passed_validators=False,
                    deterministic=DeterministicResult(
                        passed=False,
                        checks=gate_result.checks,
                        reasons=gate_result.reasons,
                        artifact_hash=gate_result.artifact_hash,
                        failure_summary=gate_result.failure_summary,
                        status_summary=gate_result.status_summary,
                    ),
                )

        eval_models = self._get_models(TaskType.EVALUATE)
        if not eval_models:
            logger.debug("  %s: no eval models available, returning 0.5", task.id)
            return CritiqueReport(task_id=task.id, score=0.5, passed_validators=True, scored=False)

        eval_prompt = (
            f"Score this output on a scale of 0.0 to 1.0.\n"
            f"Evaluate: correctness, completeness, quality, adherence to task.\n"
            f"Identify specific issues as BLOCKER (must fix), MAJOR (should fix), "
            f"MINOR (nice to fix), or SUGGESTION (optional).\n\n"
            f"TASK: {task.prompt}\n"
            f"{_project_note(task)}"
            f"ACCEPTANCE THRESHOLD: {task.acceptance_threshold}\n\n"
            f"OUTPUT:\n{output}\n\n"
            f'Return ONLY JSON: {{"score": <float>, '
            f'"issues": [{{"severity": "blocker|major|minor|suggestion", '
            f'"category": "security|architecture|style|correctness|performance|completeness", '
            f'"description": "...", '
            f'"location": "<optional>", '
            f'"suggestion": "<optional>"}}]}}'
        )

        scores: list[float] = []
        response: Any = None
        for eval_model in eval_models[:_MAX_SCORERS]:
            logger.debug("  %s: evaluating with %s", task.id, eval_model.value)
            scores, response = await self._score_with(eval_model, eval_prompt, task, policy)
            if scores:
                break
            logger.warning("  %s: %s gave no usable score", task.id, eval_model.value)

        final_score = self._aggregate(scores, task.id)

        if scores and self._telemetry is not None:
            try:
                # The client has recorded the calls themselves.
                self._telemetry.record_quality(eval_model, final_score)
            except Exception:
                logger.debug("Telemetry recording failed for eval %s", task.id, exc_info=True)

        # Build CritiqueReport with parsed items from the first run
        items: list[CritiqueItem] = []
        last_response = response
        if scores and last_response:
            try:
                text = last_response.text
                json_data = json.loads(text[text.find("{") : text.rfind("}") + 1])
                for issue in json_data.get("issues", []):
                    try:
                        severity = CritiqueSeverity(issue.get("severity", "minor"))
                    except ValueError:
                        severity = CritiqueSeverity.MINOR
                    items.append(
                        CritiqueItem(
                            severity=severity,
                            category=issue.get("category", "correctness"),
                            description=issue.get("description", ""),
                            location=issue.get("location"),
                            suggestion=issue.get("suggestion"),
                        )
                    )
            except (json.JSONDecodeError, KeyError, TypeError):
                pass

        # Build deterministic data for the report
        deterministic_data = None
        if gate_result is not None:
            deterministic_data = DeterministicResult(
                passed=gate_result.passed,
                checks=gate_result.checks,
                reasons=gate_result.reasons,
                artifact_hash=gate_result.artifact_hash,
                failure_summary=gate_result.failure_summary,
                status_summary=gate_result.status_summary,
            )

        return CritiqueReport(
            task_id=task.id,
            score=final_score,
            scored=bool(scores),
            items=items,
            passed_validators=True,
            model_used=eval_model.value if eval_model else None,
            tokens_used=(
                getattr(last_response, "input_tokens", 0)
                + getattr(last_response, "output_tokens", 0)
                if last_response
                else 0
            ),
            deterministic=deterministic_data,
        )

    # -- Helpers -------------------------------------------------------------

    async def _score_with(
        self, model: Model, prompt: str, task: Task, policy: _ResiliencePolicy | None
    ) -> tuple[list[float], Any]:
        """Ask *model* for its scores; also return its last response.

        A run that fails, or whose answer holds no score, adds none: a made-up number
        would look like a verdict. The same question to the same model would fail the same
        way, so the next model is asked instead.
        """
        scores: list[float] = []
        response: Any = None
        for run in range(self._consistency_runs):
            try:
                answer = await self._client.call(
                    model,
                    prompt,
                    system=self._SYSTEM_PROMPT,
                    max_tokens=_SCORE_MAX_TOKENS,
                    temperature=0.1,
                    timeout=60,
                    policy=policy,
                    task_type=TaskType.EVALUATE,
                    # A saved answer would only agree with itself.
                    bypass_cache=run > 0,
                )
                response = answer
                score = self.read_score(answer.text)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning(
                    "Evaluation run %d/%d failed: %s", run + 1, self._consistency_runs, exc
                )
                break
            if score is None:
                break
            scores.append(score)
            if abs(score - task.acceptance_threshold) > _CLOSE_CALL:
                break
            if self._write_reserve is not None and not self._write_reserve.allows_extra():
                break
        return scores, response

    def _aggregate(self, scores: list[float], task_id: str) -> float:
        """Apply self-consistency aggregation across N scoring runs.

        - 0 runs → 0.5 safe default.
        - 1 run  → that run.
        - 2 runs → mean, unless Δ > threshold (high disagreement) → lower score.
        - 3+ runs → median (robust to a single outlier run); still logs when the
          max-min spread exceeds the threshold.

        BUGFIX: the previous implementation handled only len == 2 and returned
        ``scores[0]`` for any other length, silently discarding runs 2..N when
        ``consistency_runs`` was configured above 2.
        """
        if not scores:
            return 0.5
        if len(scores) == 1:
            return scores[0]

        spread = max(scores) - min(scores)
        if len(scores) == 2:
            if spread > self._consistency_delta:
                logger.warning(
                    "Evaluation inconsistency for %s: %.3f vs %.3f (delta=%.3f > %.2f). "
                    "Using lower score.",
                    task_id,
                    scores[0],
                    scores[1],
                    spread,
                    self._consistency_delta,
                )
                return min(scores)
            return sum(scores) / len(scores)

        # 3+ runs: median is robust to one bad run; warn on high spread.
        ordered = sorted(scores)
        mid = len(ordered) // 2
        median = ordered[mid] if len(ordered) % 2 == 1 else (ordered[mid - 1] + ordered[mid]) / 2
        if spread > self._consistency_delta:
            logger.warning(
                "Evaluation inconsistency for %s across %d runs (spread=%.3f > %.2f). "
                "Using median=%.3f.",
                task_id,
                len(scores),
                spread,
                self._consistency_delta,
                median,
            )
        return median

    @staticmethod
    def parse_score(text: str) -> float:
        """Like ``read_score``, with 0.5 for a text that holds no score."""
        score = EvaluatorService.read_score(text)
        return 0.5 if score is None else score

    @staticmethod
    def read_score(text: str) -> float | None:
        """
        Normalise raw LLM evaluation text to a float in [0.0, 1.0].

        Tries (in order):
          1. Direct JSON / json5 parse (handles markdown fences)
          2. Regex patterns for common human-readable formats
          3. Any bare float between 0 and 1 in the text
          4. Returns None: the text holds no score
        """
        text = text.strip()

        # Strip reasoning-model thinking so numbers inside the chain-of-thought
        # are never mistaken for the score (closed blocks, then truncated tail).
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
        text = re.sub(r"<think>.*$", "", text, flags=re.DOTALL | re.IGNORECASE).strip()

        logger.debug("parse_score: input length=%d", len(text))

        # -- Try 1: JSON / json5 ----------------------------------------------
        try:
            if text.startswith("```"):
                text = re.sub(r"^```\w*\n?", "", text)
                text = re.sub(r"\n?```$", "", text)
                text = text.strip()

            try:
                import json5

                data = json5.loads(text)
            except (ImportError, Exception):
                data = json.loads(text)

            if isinstance(data, dict):
                found = data.get("score", data.get("Score"))
                if found is None:
                    return None
                score = float(found)
            elif isinstance(data, (int, float)):
                score = float(data)
            else:
                match = re.search(r"([0-9]*\.?[0-9]+)", str(data))
                if match is None:
                    return None
                score = float(match.group(1))
            # Same scale rules as the text patterns: >10 is out of 100, >1 out of 10.
            if score > 10:
                score = score / 100.0
            elif score > 1:
                score = score / 10.0

            logger.debug("parse_score: JSON score=%.3f", score)
            return max(0.0, min(1.0, score))

        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            logger.debug("parse_score: JSON parse failed: %s", exc)

        # -- Try 2: common human-readable patterns ----------------------------
        _PATTERNS = [
            r'"?score"?\s*[:=]\s*([0-9]*\.?[0-9]+)',
            r"\u8bc4\u5206\s*[:=]\s*([0-9]*\.?[0-9]+)",
            r"\u5f97\u5206\s*[:=]\s*([0-9]*\.?[0-9]+)",
            r"([0-9]\.[0-9]{1,2})\s*/\s*1\b",
            r"([0-9]{1,2})\s*%",
            r"([0-9]+(?:\.[0-9]+)?)\s*/\s*10\b",
            r"([0-9]+(?:\.[0-9]+)?)\s*/\s*100\b",
            r"\bout\s+of\s+10[,.\s:]*([0-9]+(?:\.[0-9]+)?)",
            r"([0-9]+(?:\.[0-9]+)?)\s+out\s+of\s+10",
            r"rating\s*[:=]\s*([0-9]*\.?[0-9]+)",
        ]
        for pattern in _PATTERNS:
            m = re.search(pattern, text, re.IGNORECASE)
            if m:
                score = float(m.group(1))
                # Read the scale from the matched text: the pattern string itself
                # never matches these checks, so "1/10" used to parse as 1.0.
                matched = m.group(0)
                if re.search(r"/\s*100\b|%", matched):
                    score = score / 100.0
                elif re.search(r"/\s*10\b|out\s+of\s+10", matched, re.IGNORECASE):
                    score = score / 10.0
                elif score > 10:
                    score = score / 100.0
                elif score > 1:
                    score = score / 10.0
                logger.debug("parse_score: regex pattern '%s' matched %.3f", pattern, score)
                return max(0.0, min(1.0, score))

        # -- Try 3: bare float ------------------------------------------------
        m = re.search(r"\b(0\.[0-9]+|1\.0+)\b", text)
        if m:
            score = float(m.group(1))
            logger.debug("parse_score: bare float=%.3f", score)
            return max(0.0, min(1.0, score))

        logger.warning("parse_score: could not parse from: %s\u2026", text[:150])
        return None
