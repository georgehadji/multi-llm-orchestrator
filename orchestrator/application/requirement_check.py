"""
RequirementCheck: asks small models, for each requirement of a file, whether it is met.

It only records. No score, status or retry depends on it. The answers are kept next to the
score of the same attempt, to find out how often they are right.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from ..domain.billing import billed_cost
from ..domain.decision_model import REQUIREMENT_CHECKERS, DecisionModel
from ..models import TaskType

logger = logging.getLogger("orchestrator.application.requirement_check")

MAX_REQUIREMENTS = 40
# Below this probability a requirement is named in the log as doubtful.
DOUBTFUL_BELOW = 0.5

_FENCED = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_BULLET = re.compile(r"^(?:[-*•]|\(?\d+[.)])\s+")
_SENTENCE_END = re.compile(r"(?<!e\.g\.)(?<!i\.e\.)(?<!etc\.)(?<=[.!?;])\s+(?=[^a-z\s])|;\s+")


def requirements_of(prompt: str) -> list[str]:
    """Split a task's instructions into single statements, in order and without repeats.

    A bullet keeps the line that introduces its list. Code examples are left out.
    """
    found: list[str] = []
    intro = ""
    for raw in _FENCED.sub("\n", prompt).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            intro = ""
            continue
        bullet = _BULLET.match(line)
        if bullet:
            line = line[bullet.end() :]
        elif line.endswith(":"):
            intro = line
            continue
        else:
            intro = ""
        for part in _SENTENCE_END.split(line):
            part = part.strip().rstrip(";")
            if len(part.split()) >= 3 or (intro and part):
                found.append(f"{intro} {part}".strip())
    return list(dict.fromkeys(found))


def questions_about(requirements: list[str]) -> dict[str, Any]:
    """One yes-or-no question per requirement, named r1, r2 and so on."""
    return {
        f"r{number}": {
            "type": "noul",
            "instructions": f"Does `code` meet this requirement from `task`? {text}",
            "criteria": {
                "true": "`code` does everything this requirement says",
                "false": "Something this requirement says is missing or wrong in `code`",
            },
        }
        for number, text in enumerate(requirements, 1)
    }


class RequirementCheck:
    """Asks about one attempt's output and returns what to record."""

    def __init__(self, client: Any, budget: Any) -> None:
        self._client = client
        self._budget = budget

    async def record(self, ctx: Any) -> None:
        """Add the answers about ``ctx.output`` to ``ctx.requirement_checks``. Never raises."""
        checks = ctx.requirement_checks
        if (
            ctx.task.type != TaskType.CODE_GEN
            or not ctx.output.strip()
            or not self._client.has_openrouter_key
            # A retry that could not run leaves the earlier output in place.
            or (checks and checks[-1]["output"] == ctx.output)
        ):
            return
        try:
            check = await self._ask(ctx)
        except Exception as exc:
            logger.warning("Requirement check of %s failed: %s", ctx.task.id, exc)
            return
        if check:
            checks.append(check)

    async def _ask(self, ctx: Any) -> dict[str, Any] | None:
        every = requirements_of(ctx.task.prompt)
        asked = every[:MAX_REQUIREMENTS]
        if not asked:
            return None
        state = {"file": ctx.task.target_path, "task": ctx.task.prompt, "code": ctx.output}
        questions = questions_about(asked)
        answers: dict[str, dict[str, float]] = {}
        cost = 0.0
        replies = await asyncio.gather(
            *(self._pay_and_send(model, state, questions) for model in REQUIREMENT_CHECKERS),
            return_exceptions=True,
        )
        for model, reply in zip(REQUIREMENT_CHECKERS, replies):
            if isinstance(reply, Exception):
                logger.warning("No answer from %s on %s: %s", model.value, ctx.task.id, reply)
                continue
            if isinstance(reply, BaseException):
                raise reply
            cost += billed_cost(reply.get("usage")) or 0.0
            answers[model.value] = {
                name: float(answer["noul"]) for name, answer in reply["answers"].items()
            }
        if not answers:
            return None
        check = {
            "attempt": ctx.attempt + 1,
            "requirements": [
                {
                    "text": text,
                    # How likely each model finds it that the requirement is met.
                    "met": {model: met.get(f"r{number}") for model, met in answers.items()},
                }
                for number, text in enumerate(asked, 1)
            ],
            "not_asked": len(every) - len(asked),
            # What the other judges said about the same output.
            "score": None if ctx.evaluation_failed else ctx.score,
            "checks_passed": ctx.deterministic_check_passed,
            "critique": ctx.critique,
            "output": ctx.output,
            "cost_usd": cost,
        }
        for model_id, met in answers.items():
            doubtful = [
                text
                for number, text in enumerate(asked, 1)
                if met.get(f"r{number}", 1.0) < DOUBTFUL_BELOW
            ]
            logger.info(
                "Requirement check (recorded only) of %s, attempt %d, by %s: "
                "%d of %d doubtful, score %s%s",
                ctx.task.target_path or ctx.task.id,
                check["attempt"],
                model_id,
                len(doubtful),
                len(asked),
                check["score"],
                f"; doubtful: {doubtful}" if doubtful else "",
            )
        return check

    async def _pay_and_send(
        self, model: DecisionModel, state: dict[str, Any], questions: dict[str, Any]
    ) -> Any:
        """Send the questions within the budget, and charge what they cost."""
        # Three characters per token is on the high side, so the hold covers the bill.
        tokens = len(json.dumps([state, questions])) / 3
        held = tokens * model.usd_per_1m_input / 1e6
        if not await self._budget.reserve(held):
            raise RuntimeError("no budget left for it")
        try:
            reply = await self._client.decide(model, state, questions)
        except BaseException:  # a cancelled call must give its hold back too
            await self._budget.release_reservation(held)
            raise
        cost = billed_cost(reply.get("usage"))
        await self._budget.commit_reservation(held, held if cost is None else cost, "evaluation")
        return reply
