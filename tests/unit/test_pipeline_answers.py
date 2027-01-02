"""How the reasoning pipelines read a model's JSON answer (DA-46)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.engine_core.pipeline import PipelineContext
from orchestrator.models import Task, TaskType
from orchestrator.reasoning.ara_pipelines import (
    JuryPipeline,
    MultiPerspectivePipeline,
    PersuasionDefensePipeline,
)

pytestmark = pytest.mark.unit


def _pipeline(cls, answer=None):
    client = MagicMock()
    client.call = AsyncMock(side_effect=answer)
    return cls(client=client, cache=MagicMock())


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"claims": [{"text": "a"}, {"text": "b"}]}', {"claims": [{"text": "a"}, {"text": "b"}]}),
        ('Sure:\n```json\n{"a": {"b": 1}}\n```\nDone {ok}.', {"a": {"b": 1}}),
        ('Use {name} here. {"a": 1}', {"a": 1}),
        ('As [1] says: {"a": 1}', {"a": 1}),
        ('{"a": "a } brace"}', {"a": "a } brace"}),
        ('[{"a": 1}]', {"a": 1}),
        ("[1, 2]", None),
        ("no json", None),
        ("", None),
    ],
)
def test_extract_json_returns_the_outermost_object(text, expected):
    assert _pipeline(PersuasionDefensePipeline)._extract_json(text) == expected


@pytest.mark.parametrize(
    "text, expected",
    [
        ('[{"a": {"b": 1}}, {"a": 2}]', [{"a": {"b": 1}}, {"a": 2}]),
        ('As [1] says: {"scores": [{"a": 1}]}', [{"a": 1}]),
        ('[{"a": 1}, "note"]', [{"a": 1}]),
        ('{"a": 1}', []),
        ("no json", []),
    ],
)
def test_extract_json_list_returns_the_objects_of_the_first_list(text, expected):
    assert _pipeline(PersuasionDefensePipeline)._extract_json_list(text) == expected


def _task(prompt: str) -> Task:
    return Task(id="t", type=TaskType.EVALUATE, prompt=prompt)


class _Verifier:
    """Answers each phase of the claim check and keeps the prompts."""

    def __init__(self, claims, verdicts) -> None:
        self.replies = {"claims": claims, "verdicts": verdicts, "conflicts": []}
        self.prompts: dict[str, list[str]] = {name: [] for name in self.replies}

    async def answer(self, *, system, prompt, **_kwargs):
        name = next(n for n in self.replies if f"'{n}'" in system or f'"{n}"' in system)
        self.prompts[name].append(prompt)
        return MagicMock(text=json.dumps({name: self.replies[name]}))


async def test_claims_are_checked_against_the_source_in_one_call():
    verifier = _Verifier(
        claims=[{"text": "sorts in place", "category": "b"}, {"text": "is O(n)", "category": "b"}],
        verdicts=[{"claim": 1, "score": 0.9}, {"claim": 2, "score": 0.1}],
    )

    result = await _pipeline(PersuasionDefensePipeline, verifier.answer).execute(
        _task("def f(x): x.sort()"), context="write a sort"
    )

    (prompt,) = verifier.prompts["verdicts"]
    for part in ("def f(x): x.sort()", "write a sort", "sorts in place", "is O(n)"):
        assert part in prompt
    assert result.score == pytest.approx(0.5)
    assert result.metadata["claims"] == 2
    assert result.metadata["checked"] == 2
    assert result.metadata["verified"] == 1
    assert result.metadata["unsupported"] == [{"claim": "is O(n)", "score": 0.1}]


async def test_odd_verdicts_are_left_out():
    verifier = _Verifier(
        claims=["a", "b", "c", 7, {"category": "no text"}],
        verdicts=[
            "claim 1 is fine",
            {"claim": 1, "score": "high"},
            {"claim": 1, "score": None},
            {"claim": 2, "score": 5},
            {"claim": 99, "score": 0.1},
            {"claim": "x", "score": 0.1},
            {"score": 0.1},
            {"claim": 3, "score": float("nan")},
            {"claim": 2, "score": 0.0},
        ],
    )

    result = await _pipeline(PersuasionDefensePipeline, verifier.answer).execute(_task("text"))

    assert result.metadata["claims"] == 3
    assert result.metadata["checked"] == 1  # only "b", with its score limited to 1.0
    assert result.score == 1.0


@pytest.mark.parametrize(
    "answer",
    [
        '{"verdicts": [{"claim": "1", "score": "0.2"}]}',
        '{"verdicts": [{"claim": "1. a claim", "score": 0.2}]}',
        '[{"claim": 1, "score": 0.2}]',
        '{"verdicts": [{"claim": 1, "score": 0.2}, {"claim": 2, "sco',
    ],
)
async def test_verdicts_are_read_in_the_forms_models_use(answer):
    async def reply(*, system, **_kwargs):
        text = answer if "NLI" in system else '{"claims": [{"text": "a claim"}, {"text": "b"}, {"te'
        return MagicMock(text=text)

    result = await _pipeline(PersuasionDefensePipeline, reply).execute(_task("text"))

    assert result.metadata["claims"] == 2
    assert result.metadata["unsupported"] == [{"claim": "a claim", "score": 0.2}]


@pytest.mark.parametrize("conflicts", ["None found", 2, RuntimeError("provider down")])
async def test_an_unusable_conflict_answer_keeps_the_verdicts(conflicts):
    async def reply(*, system, **_kwargs):
        if "conflict analysis" in system:
            if isinstance(conflicts, Exception):
                raise conflicts
            return MagicMock(text=json.dumps({"conflicts": conflicts}))
        if "NLI" in system:
            return MagicMock(text='[{"claim": 1, "score": 0.9}, {"claim": 2, "score": 0.9}]')
        return MagicMock(text='{"claims": ["a", "b"]}')

    result = await _pipeline(PersuasionDefensePipeline, reply).execute(_task("text"))

    assert (result.score, result.metadata["checked"]) == (0.9, 2)


async def test_a_long_list_of_claims_is_limited():
    verifier = _Verifier(claims=[f"claim {i}" for i in range(50)], verdicts=[])

    result = await _pipeline(PersuasionDefensePipeline, verifier.answer).execute(_task("text"))

    assert result.metadata["claims"] == PersuasionDefensePipeline.MAX_CLAIMS


def test_the_claim_check_stays_with_the_output_it_read():
    ctx = PipelineContext(task=_task("text"))
    ctx.set_new_output("first")
    ctx.claim_check = {"would_block": False}
    first = ctx.snapshot()

    ctx.set_new_output("second")
    assert ctx.claim_check is None
    ctx.claim_check = {"would_block": True}
    ctx.restore(first)

    assert ctx.to_task_result().metadata["claim_check"] == {"would_block": False}


@pytest.mark.parametrize("claims", ["a text", 5, None, []])
async def test_no_usable_claims_means_nothing_was_checked(claims):
    verifier = _Verifier(claims=claims, verdicts=[])

    result = await _pipeline(PersuasionDefensePipeline, verifier.answer).execute(_task("text"))

    assert verifier.prompts["verdicts"] == []
    assert result.metadata["checked"] == 0


async def test_listed_perspective_scores_stay_between_zero_and_one():
    async def answer(*, system, **_kwargs):
        if "Score each perspective" in system:
            marks = dict.fromkeys(["logical_consistency", "feasibility", "completeness"], 8)
            names = ["constructive", "destructive", "systemic", "minimalist"]
            return MagicMock(
                text=json.dumps([{"perspective": n, "novelty": 8, **marks} for n in names])
            )
        return MagicMock(text="an answer")

    result = await _pipeline(MultiPerspectivePipeline, answer).execute(_task("explain"))

    assert result.score == pytest.approx(0.8)


async def test_jury_survives_the_list_of_verifications_it_asks_for():
    async def answer(*, system, **_kwargs):
        if "You are a verifier" in system:
            return MagicMock(
                text='[{"claim": "x", "verified": false}, {"claim": "y", "verified": true}]'
            )
        return MagicMock(text="an answer")

    result = await _pipeline(JuryPipeline, answer).execute(_task("explain"))

    assert result.score == pytest.approx((5.0 - 0.1) / 10)
