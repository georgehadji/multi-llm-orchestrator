"""Regression tests: stages and the retry loop (DA-07, DA-09, DA-14, DA-25, DA-30).

Each test runs one task through the real pipeline. Only the provider call is faked.
"""

from __future__ import annotations

import asyncio
import json
import time

import pytest

from orchestrator.budget import Budget
from orchestrator.crosscutting.config import flags
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager, _result_from_dict, _result_to_dict
from orchestrator.models import Model, Task, TaskStatus, TaskType
from orchestrator.quality import validators

pytestmark = pytest.mark.integration

CODE = "def add(a: int, b: int) -> int:\n    return a + b\n"


@pytest.fixture
async def run(tmp_path, monkeypatch):
    """Run one task. ``answer(role, prompt, model)`` returns the text of each call."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    made = []

    async def _run(task, answer):
        orch = Orchestrator(
            budget=Budget(max_usd=5),
            cache=DiskCache(tmp_path / "c.db"),
            state_manager=StateManager(tmp_path / "s.db"),
        )
        made.append(orch)
        last = ""

        async def dispatch(*, model_id, messages, **_k):
            nonlocal last
            system, prompt = messages[0]["content"], messages[-1]["content"]
            if "Adversarial code reviewer" in system:
                role = "judge"
            elif "You are a code reviewer" in system:
                role = "reviewer"
            elif "claim" in system.lower() or "auditor" in system:
                role = "verifier"
            else:
                role = "author"
            if "[Revision required]" in prompt:
                text = last  # the preflight revision of a short answer changes nothing
            else:
                text = answer(role, prompt, Model(model_id))
            last = text if role == "author" else last
            return APIResponse(text, Model(model_id), 1, 1, 0.001)

        # Below UnifiedClient.call, so its own checks still run.
        orch.client._dispatch = dispatch
        return await orch._execute_task(task)

    yield _run
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


def _task(**kwargs) -> Task:
    return Task(**{"id": "t", "type": TaskType.REASONING, "prompt": "explain it", **kwargs})


def _answers(author, score=0.95, reviewer="fine", verifier="{}"):
    fixed = {
        "judge": f'{{"score": {score}, "issues": []}}',
        "reviewer": reviewer,
        "verifier": verifier,
    }

    def answer(role, prompt, model):
        return author(prompt, model) if role == "author" else fixed[role]

    return answer


# DA-07


async def test_empty_retry_does_not_replace_a_good_answer(run):
    texts = iter(["a useful first answer"])
    result = await run(
        _task(acceptance_threshold=0.85), _answers(lambda *_: next(texts, ""), score=0.6)
    )

    assert result.output == "a useful first answer"
    assert result.status == TaskStatus.DEGRADED


# DA-09


async def test_failed_hard_validator_vetoes_the_output(run):
    prompts = []

    def author(prompt, _model):
        prompts.append(prompt)
        return "this is : not json"

    result = await run(
        _task(hard_validators=["json_schema"], acceptance_threshold=0.85), _answers(author)
    )

    assert result.deterministic_check_passed is False
    assert result.score <= 0.15
    assert result.status == TaskStatus.DEGRADED
    assert len(prompts) == 3
    assert "Invalid JSON" in prompts[1]


async def test_retry_that_passes_the_hard_validator_is_accepted(run):
    texts = iter(["this is : not json"])
    result = await run(
        _task(hard_validators=["json_schema"], acceptance_threshold=0.85),
        _answers(lambda *_: next(texts, '{"ok": true}')),
    )

    assert result.output == '{"ok": true}'
    assert result.status == TaskStatus.COMPLETED
    assert result.deterministic_check_passed is True
    assert "Invalid JSON" not in result.critique


async def test_blocking_validator_does_not_stop_the_event_loop(run, monkeypatch):
    def slow(_output):
        time.sleep(0.5)
        return validators.ValidationResult(True, "", "pytest")

    monkeypatch.setitem(validators.VALIDATORS, "pytest", slow)
    window = []

    async def ticker(gaps):
        while True:
            start = time.monotonic()
            await asyncio.sleep(0.01)
            gaps.append(time.monotonic() - start)

    tick = asyncio.create_task(ticker(window))
    await run(_task(prompt="write python", hard_validators=["pytest"]), _answers(lambda *_: CODE))
    tick.cancel()

    assert len(window) > 10
    assert max(window) < 0.45


# DA-14


async def test_verifier_error_does_not_fail_a_good_task(run, monkeypatch):
    monkeypatch.setattr(flags, "claim_check_enabled", True)
    # The claim extractor answers with JSON of the wrong shape.
    result = await run(
        _task(type=TaskType.CODE_GEN, prompt="write add"),
        _answers(lambda *_: CODE, verifier="[1, 2]"),
    )

    assert result.status == TaskStatus.COMPLETED


async def test_unsupported_claims_are_recorded_but_do_not_block(run, monkeypatch):
    monkeypatch.setattr(flags, "claim_check_enabled", True)
    verifier = (
        '{"claims": [{"text": "is thread-safe"}], "verdicts": [{"claim": 1, "score": 0.1}], '
        '"conflicts": [], "tactics": []}'
    )
    result = await run(
        _task(type=TaskType.CODE_GEN, prompt="write add"),
        _answers(lambda *_: CODE, verifier=verifier),
    )

    assert result.status == TaskStatus.COMPLETED
    assert "stop_reason" not in result.metadata
    check = {
        "score": 0.1,
        "claims": 1,
        "checked": 1,
        "verified": 0,
        "conflicts": 0,
        "unsupported": [{"claim": "is thread-safe", "score": 0.1}],
        "would_block": True,
    }
    assert result.metadata["claim_check"] == check
    saved = json.loads(json.dumps(_result_to_dict(result)))
    assert _result_from_dict(saved).metadata["claim_check"] == check


# DA-25


async def test_cross_model_review_reaches_the_retry(run):
    prompts = []
    reviews = iter(["REVIEW-1", "REVIEW-2", "REVIEW-3"])

    def answer(role, prompt, model):
        if role == "author":
            prompts.append(prompt)
            return f"answer {len(prompts)}"
        if role == "reviewer":
            return next(reviews)
        return f'{{"score": {0.5 + len(prompts) / 10}, "issues": []}}'

    await run(_task(acceptance_threshold=0.95), answer)

    assert len(prompts) == 3
    assert "REVIEW-1" in prompts[1] and "answer 1" in prompts[1]
    # The third answer gets no review: no retry would read it.
    assert next(reviews) == "REVIEW-3"
    # A review describes one answer, so the next retry gets only the new one.
    assert "REVIEW-2" in prompts[2] and "REVIEW-1" not in prompts[2]


# DA-30


async def test_low_quality_code_is_retried_until_that_stops_helping(run):
    used = []

    def author(_prompt, model):
        used.append(model)
        return CODE

    await run(_task(type=TaskType.CODE_GEN, prompt="write add"), _answers(author, score=0.4))

    assert len(used) == 2
    assert used[1] != used[0]
