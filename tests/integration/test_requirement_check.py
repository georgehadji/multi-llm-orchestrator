"""The requirement check records a second opinion on each attempt and changes nothing else."""

from __future__ import annotations

import json

import httpx
import pytest

from orchestrator.application.requirement_check import MAX_REQUIREMENTS, requirements_of
from orchestrator.budget import Budget
from orchestrator.crosscutting.config import flags
from orchestrator.domain.decision_model import REQUIREMENT_CHECKERS
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure import decisions
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager, _result_from_dict, _result_to_dict
from orchestrator.models import Model, ProjectState, Task, TaskStatus, TaskType
from orchestrator.output_writer import _write_summary_json
from orchestrator.policy import Policy, PolicySet

pytestmark = pytest.mark.integration

real_ask = decisions.ask  # before conftest puts an offline one in its place

PROMPT = "Write `add` in app/sums.py. It must accept integers and raise TypeError for text."


@pytest.fixture
async def orch(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    made = []

    def make(scores=(0.95,)):
        orch = Orchestrator(
            budget=Budget(max_usd=5),
            cache=DiskCache(tmp_path / f"c{len(made)}.db"),
            state_manager=StateManager(tmp_path / f"s{len(made)}.db"),
        )
        made.append(orch)
        written = []

        async def dispatch(*, model_id, messages, **_k):
            system = messages[0]["content"]
            if "code reviewer" in system:
                score = scores[min(len(written), len(scores)) - 1]
                text = json.dumps({"score": score, "critique": "no check for text"})
            else:
                written.append(1)
                text = f"def add(a: int, b: int) -> int:\n    return a + b  # {len(written)}\n"
            return APIResponse(text, Model(model_id), 1, 1, 0.001)

        orch.client._dispatch = dispatch
        return orch

    yield make
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


@pytest.fixture
def asked(monkeypatch):
    """Answer every question: the first requirement is met, the others are not."""
    calls = []

    async def ask(_key, model, state, questions):
        calls.append((state, questions, model))
        return {
            "answers": {name: {"noul": 0.9 if name == "r1" else 0.1} for name in questions},
            "usage": {"cost": 0.0001},
        }

    monkeypatch.setattr(decisions, "ask", ask)
    return calls


def _task(**kwargs) -> Task:
    values = {"id": "t", "type": TaskType.CODE_GEN, "prompt": PROMPT, "target_path": "app/sums.py"}
    return Task(**{**values, **kwargs})


async def test_answers_are_recorded_and_change_nothing(orch, asked, tmp_path):
    with_check = await orch()._execute_task(_task())
    (check,) = with_check.metadata["requirement_checks"]

    models = [model.value for model in REQUIREMENT_CHECKERS]
    assert [call[2] for call in asked] == models
    assert [r["met"] for r in check["requirements"]] == [
        dict.fromkeys(models, m) for m in (0.9, 0.1)
    ]
    assert check["requirements"][0]["text"] == "Write `add` in app/sums.py."
    assert (check["attempt"], check["not_asked"], check["cost_usd"]) == (1, 0, 0.0002)
    assert check["score"] == with_check.score
    assert check["output"] == with_check.output
    assert asked[0][0]["code"] == with_check.output

    flags_off = orch()
    flags_off._pipeline_executor._requirement_check = None
    without = await flags_off._execute_task(_task())
    assert (with_check.status, with_check.score) == (without.status, without.score)
    assert with_check.cost_usd == pytest.approx(without.cost_usd + 0.0002)

    saved = json.loads(json.dumps(_result_to_dict(with_check)))
    assert _result_from_dict(saved).metadata["requirement_checks"] == [check]

    state = ProjectState("p", "c", Budget(), {"t": _task()}, {"t": with_check})
    _write_summary_json(state, tmp_path, {}, "p")
    (task,) = json.loads((tmp_path / "summary.json").read_text())["tasks"]
    (reported,) = task["requirement_checks"]
    assert reported["delivered"] is True
    assert "output" not in reported
    assert reported["requirements"] == check["requirements"]


async def test_every_attempt_keeps_its_own_answers(orch, asked):
    result = await orch(scores=(0.3, 0.95))._execute_task(_task(max_iterations=3))

    checks = result.metadata["requirement_checks"]
    assert len(checks) > 1
    assert len({check["output"] for check in checks}) == len(checks)
    assert checks[0]["score"] < checks[-1]["score"]


async def test_a_failing_decision_model_leaves_the_task_alone(orch):
    made = orch()  # conftest's offline answer raises
    result = await made._execute_task(_task())

    assert result.status == TaskStatus.COMPLETED
    assert "requirement_checks" not in result.metadata
    assert made.budget._reserved_usd == pytest.approx(0)


@pytest.mark.parametrize(
    "policy, calls",
    [
        (Policy(name="no training", allow_training_on_output=False), 2),
        (Policy(name="one vendor", allowed_providers=["google"]), 1),
        (Policy(name="another", allowed_providers=["openai"]), 0),
    ],
)
async def test_policies_hold_for_the_decision_model(orch, asked, policy, calls):
    made = orch()
    made._c.policy_guard.get_policy_set = lambda: PolicySet(global_policies=[policy])
    await made._pipeline_executor._requirement_check.record(_context())

    assert len(asked) == calls


def _context(**kwargs):
    from orchestrator.engine_core.pipeline import PipelineContext

    return PipelineContext(task=_task(**kwargs), output="def add(a, b): ...")


async def test_only_written_code_is_checked(orch, asked):
    check = orch()._pipeline_executor._requirement_check
    await check.record(_context(type=TaskType.REASONING))
    same = _context()
    await check.record(same)
    await check.record(same)  # a retry that could not run

    assert len(asked) == len(REQUIREMENT_CHECKERS)


async def test_it_is_on_by_default_and_can_be_switched_off(orch, monkeypatch):
    assert type(flags).model_fields["requirement_check_enabled"].default is True
    monkeypatch.setattr(flags, "requirement_check_enabled", False)
    assert orch()._pipeline_executor._requirement_check is None


async def test_the_request_always_asks_for_an_endpoint_that_keeps_nothing(monkeypatch):
    sent = []

    def answer(request):
        sent.append(request)
        return httpx.Response(200, json={"answers": {"r1": {"noul": 1}}})

    client = httpx.AsyncClient
    monkeypatch.setattr(
        decisions.httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(answer), **kw),
    )
    reply = await real_ask("key", "a/model", {"code": "x"}, {"r1": {"type": "noul"}})

    body = json.loads(sent[0].content)
    assert reply["answers"]["r1"]["noul"] == 1
    assert str(sent[0].url) == "https://openrouter.ai/api/v1/decisions"
    assert body["model"] == "a/model"
    assert body["provider"] == {"data_collection": "deny", "zdr": True}


def test_requirements_are_single_statements():
    prompt = """# Task
Create app/auth.py. Use bcrypt, e.g. Passlib; raise AuthError on a bad token.
Endpoints:
- POST /login returns a token
- POST /logout
```python
x = 1. Not a requirement
```
Create app/auth.py."""
    assert requirements_of(prompt) == [
        "Use bcrypt, e.g. Passlib",
        "raise AuthError on a bad token.",
        "Endpoints: POST /login returns a token",
        "Endpoints: POST /logout",
    ]


async def test_requirements_beyond_the_limit_are_counted(orch, asked):
    many = "\n".join(f"- Support option number {n}" for n in range(MAX_REQUIREMENTS + 2))
    ctx = _context(prompt=many)
    await orch()._pipeline_executor._requirement_check.record(ctx)

    (check,) = ctx.requirement_checks
    assert (len(check["requirements"]), check["not_asked"]) == (MAX_REQUIREMENTS, 2)


async def test_one_model_failing_keeps_the_answers_of_the_other(orch, monkeypatch):
    first, second = (model.value for model in REQUIREMENT_CHECKERS)

    async def ask(_key, model, _state, questions):
        if model == first:
            raise RuntimeError("busy")
        return {"answers": {name: {"noul": 0.8} for name in questions}, "usage": {"cost": 0.0001}}

    monkeypatch.setattr(decisions, "ask", ask)
    ctx = _context()
    made = orch()
    await made._pipeline_executor._requirement_check.record(ctx)

    (check,) = ctx.requirement_checks
    assert [r["met"] for r in check["requirements"]] == [{second: 0.8}] * 2
    assert made.budget._reserved_usd == pytest.approx(0)
