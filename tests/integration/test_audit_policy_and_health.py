"""Regression tests: job policies (DA-01) and model health (DA-26) are obeyed."""

from __future__ import annotations

import argparse
import asyncio
import json
from types import SimpleNamespace

import pytest

from orchestrator.domain.step_models import DECOMPOSITION_MODELS
from orchestrator.budget import Budget
from orchestrator.domain.exceptions import PolicyError
from orchestrator.domain.model_registry import ModelRegistry
from orchestrator.engine import Orchestrator
from orchestrator.engine_core.container import ServiceContainer
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.state import StateManager, _state_from_dict, _state_to_dict
from orchestrator.models import (
    FALLBACK_CHAIN,
    ROUTING_TABLE,
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskStatus,
    TaskType,
    get_provider,
)
from orchestrator.policy import EnforcementMode, JobSpec, Policy, PolicySet, RateLimit
from orchestrator.policy_engine import PolicyViolationError
from orchestrator.project_mgmt.file import _parse_policy

pytestmark = pytest.mark.integration


@pytest.fixture
async def make(tmp_path, monkeypatch):
    """Factory for a real Orchestrator. ``sent`` lists the models really called."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    made = []

    def _make(tasks=None, db=None):
        n = len(made)
        orch = Orchestrator(
            budget=Budget(max_usd=5),
            cache=DiskCache(tmp_path / f"c{n}.db"),
            state_manager=StateManager(db or tmp_path / f"s{n}.db"),
        )
        sent = []

        async def dispatch(*, model_id, messages, **_k):
            model = Model(model_id)
            sent.append((model, messages[-1]["content"]))
            judge = "Adversarial code reviewer" in messages[0]["content"]
            text = '{"score": 0.95, "issues": []}' if judge else "a good answer"
            return APIResponse(text, model, 1, 1, 0.01)

        # Below UnifiedClient.call, so the client's own policy check still runs.
        orch.client._dispatch = dispatch
        if tasks is not None:

            async def decompose(*_a, **_k):
                return SimpleNamespace(succeeded=True, tasks=tasks, error=None)

            orch._project_runner._generator = SimpleNamespace(decompose=decompose)
        made.append(orch)
        return orch, sent

    yield _make
    for orch in made:
        await orch.state_mgr.close()
        await orch.cache.close()


def _task(task_id: str = "t", **kwargs) -> Task:
    return Task(id=task_id, type=TaskType.REASONING, prompt=f"explain {task_id}", **kwargs)


def _block(*providers: str) -> Policy:
    return Policy(name="p", blocked_providers=list(providers))


def _spec(policy_set: PolicySet) -> JobSpec:
    return JobSpec(
        project_description="d",
        success_criteria="c",
        budget=Budget(max_usd=5),
        policy_set=policy_set,
    )


def _top_provider(orch) -> str:
    return get_provider(orch._selector.select(TaskType.REASONING))


async def test_run_job_never_calls_a_blocked_provider(make):
    orch, sent = make({"t": _task()})
    blocked = _top_provider(orch)

    state = await orch.run_job(_spec(PolicySet(global_policies=[_block(blocked)])))

    assert state.results["t"].status == TaskStatus.COMPLETED
    assert sent
    assert blocked not in {get_provider(m) for m, _ in sent}


async def test_preferred_model_does_not_override_the_policy(make):
    task = _task()
    orch, sent = make({"t": task})
    top = orch._selector.select(TaskType.REASONING)
    task.preferred_model = top

    state = await orch.run_job(_spec(PolicySet(global_policies=[_block(get_provider(top))])))

    assert state.results["t"].status == TaskStatus.COMPLETED
    assert get_provider(top) not in {get_provider(m) for m, _ in sent}


async def test_job_whose_policy_refuses_every_model_fails_with_the_reason(make):
    orch, sent = make({"t": _task()})
    nobody = PolicySet(global_policies=[_block(*{get_provider(m) for m in Model})])

    with pytest.raises(PolicyViolationError, match="blocked"):
        await orch.run_job(_spec(nobody))
    with pytest.raises(PolicyViolationError, match="blocked"):
        await orch.run_project("d", "c", policy_set=nobody)
    assert sent == []


async def test_task_whose_node_policy_refuses_every_model_fails_alone(make):
    orch, sent = make({"free": _task("free"), "bound": _task("bound")})
    everyone = {get_provider(m) for m in Model}

    state = await orch.run_job(_spec(PolicySet(node_policies={"bound": [_block(*everyone)]})))

    assert state.results["free"].status == TaskStatus.COMPLETED
    assert state.results["bound"].status == TaskStatus.FAILED
    assert not [p for _, p in sent if p.startswith("explain bound")]


async def test_node_policy_applies_to_its_own_task_only(make):
    orch, sent = make({"free": _task("free"), "bound": _task("bound")})
    blocked = _top_provider(orch)

    await orch.run_job(_spec(PolicySet(node_policies={"bound": [_block(blocked)]})))

    used = {t: {get_provider(m) for m, p in sent if f"explain {t}" in p} for t in ("free", "bound")}
    assert blocked in used["free"]
    assert used["bound"] and blocked not in used["bound"]


async def test_policy_ends_with_its_job(make):
    orch, _sent = make({"t": _task()})
    top = orch._selector.select(TaskType.REASONING)
    await orch.run_job(_spec(PolicySet(global_policies=[_block(get_provider(top))])))

    assert orch._selector.select(TaskType.REASONING) == top


async def test_client_refuses_a_blocked_model_before_any_request(make):
    orch, sent = make()
    model = orch._selector.select(TaskType.REASONING)
    orch._run_ctx.active_policies = PolicySet(global_policies=[_block(get_provider(model))])

    with pytest.raises(PolicyViolationError):
        await orch.client.call(model, "hello")
    assert sent == []


async def test_streaming_run_obeys_the_policy(make):
    orch, sent = make({"t": _task()})
    blocked = _top_provider(orch)

    async for _ in orch.run_project_streaming(
        "d", "c", policy_set=PolicySet(global_policies=[_block(blocked)])
    ):
        pass

    assert sent
    assert blocked not in {get_provider(m) for m, _ in sent}


async def test_project_file_command_passes_its_policies(monkeypatch, tmp_path):
    from orchestrator.entrypoints import cli_dispatch

    policies = PolicySet(global_policies=[_block("openai")])
    loaded = SimpleNamespace(
        spec=_spec(policies),
        tdd_first=False,
        tdd_quality="standard",
        concurrency=3,
        verbose=False,
        output_dir=str(tmp_path),
        project_id="p",
    )
    seen = {}

    class FakeOrchestrator:
        def __init__(self, **_k):
            pass

        def run_project_streaming(self, **kwargs):
            seen.update(kwargs)
            raise SystemExit

    monkeypatch.setattr(cli_dispatch, "load_project_file", lambda _f: loaded)
    monkeypatch.setattr(cli_dispatch, "Orchestrator", FakeOrchestrator)
    monkeypatch.setattr(cli_dispatch, "_build_tracing_cfg", lambda _a: None)

    with pytest.raises(SystemExit):
        await cli_dispatch._async_file_project(
            argparse.Namespace(file="x.yaml", concurrency=3, verbose=False, output_dir=None)
        )

    assert seen["policy_set"] is policies


def test_guard_judges_by_the_profiles_the_caller_supplied(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    from orchestrator.application.model_profile_builder import build_default_profiles

    profiles = build_default_profiles()
    container = ServiceContainer.build(
        budget=Budget(max_usd=1), cache=DiskCache(tmp_path / "c.db"), profiles=profiles
    )
    model = next(iter(profiles))
    profiles[model].compliance_tags = []
    container.policy_guard.get_policy_set = lambda: PolicySet(
        global_policies=[Policy(name="p", pii_allowed=False)]
    )

    assert container.policy_guard.allows(model) is False
    profiles[model].compliance_tags = ["pii_allowed"]
    assert container.policy_guard.allows(model) is True


async def test_repeatedly_failing_model_is_no_longer_selected(make):
    orch, _sent = make()
    model = orch._selector.select(TaskType.CODE_GEN)

    for _ in range(5):
        await orch._record_failure(model, Exception("401 invalid_authentication"))

    assert orch._selector.select(TaskType.CODE_GEN) != model


async def test_policy_refusal_is_not_recorded_as_a_model_failure(make):
    orch, _sent = make()
    model = orch._selector.select(TaskType.CODE_GEN)
    refusal = PolicyViolationError("t", [_block(get_provider(model))], "refused")

    for _ in range(5):
        await orch._record_failure(model, refusal)

    assert orch._health_tracker.is_healthy(model)


async def test_refused_fallback_is_replaced_by_a_permitted_model(make):
    task = _task()
    orch, sent = make({"t": task})
    first = next(
        m
        for m, f in FALLBACK_CHAIN.items()
        if get_provider(m) != get_provider(f) and get_provider(m) != "deepseek"
    )
    refused = get_provider(FALLBACK_CHAIN[first])
    task.preferred_model = first
    answer = orch.client._dispatch

    async def dispatch(*, model_id, **kwargs):
        if model_id == first.value:
            raise RuntimeError("503")
        return await answer(model_id=model_id, **kwargs)

    orch.client._dispatch = dispatch

    state = await orch.run_job(_spec(PolicySet(global_policies=[_block(refused)])))

    assert state.results["t"].status == TaskStatus.COMPLETED
    assert refused not in {get_provider(m) for m, _ in sent}


async def test_answer_is_judged_by_a_permitted_model(make):
    orch, _sent = make({"t": _task()})
    blocked = get_provider(orch._selector.select(TaskType.EVALUATE))

    state = await orch.run_job(_spec(PolicySet(global_policies=[_block(blocked)])))

    # A judge that cannot be called scores a flat 0.5.
    assert state.results["t"].score > 0.9


# ── Decomposition ────────────────────────────────────────────────────────────


@pytest.fixture
def structured_call(monkeypatch):
    """Models the structured decomposer sends to its own client."""
    from orchestrator import structured_outputs

    sent = []

    async def create(*, model, **_k):
        sent.append(model)
        raise RuntimeError("stop here")

    api = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)), on=lambda *_a: None
    )
    monkeypatch.setattr(structured_outputs.TaskDecomposer, "get_client", lambda *_a: api)
    monkeypatch.setattr(structured_outputs.TaskDecomposer, "_assess_complexity", lambda *_a: 0.9)
    return sent


async def test_complex_project_is_not_upgraded_to_a_blocked_model(make, structured_call):
    orch, _sent = make()
    orch._run_ctx.active_policies = PolicySet(global_policies=[_block("anthropic")])

    await orch._decompose("a project", "criteria")

    assert structured_call
    assert not [m for m in structured_call if m.startswith("anthropic/")]


async def test_complex_project_gets_the_best_decomposition_model(make, structured_call):
    orch, _sent = make()

    await orch._decompose("a project", "criteria")

    assert structured_call[0] == DECOMPOSITION_MODELS[0].value


async def test_decomposition_model_is_a_permitted_one(make):
    orch, _sent = make()
    blocked = get_provider(orch._selector.decomposition_model("d"))
    orch._run_ctx.active_policies = PolicySet(global_policies=[_block(blocked)])

    assert get_provider(orch._selector.decomposition_model("d")) != blocked


async def test_decomposition_sends_nothing_when_no_model_is_permitted(make, structured_call):
    orch, sent = make()
    everyone = {get_provider(m) for m in Model}
    orch._run_ctx.active_policies = PolicySet(global_policies=[_block(*everyone)])

    with pytest.raises(PolicyViolationError):
        await orch._decompose("a project", "criteria")
    assert structured_call == [] and sent == []


# ── Retired and unknown models ───────────────────────────────────────────────


def _retired_across_providers() -> Model:
    return next(
        m
        for m in Model
        if (new := Model._value2member_map_.get(ModelRegistry.get_replacement_model(m.value)))
        and get_provider(new) != get_provider(m)
        and m not in ROUTING_TABLE[TaskType.IMAGE_GEN]
    )


async def test_retired_model_is_judged_by_its_replacement(make):
    orch, sent = make()
    retired = _retired_across_providers()
    replacement = Model(ModelRegistry.get_replacement_model(retired.value))
    orch._run_ctx.active_policies = PolicySet(global_policies=[_block(get_provider(replacement))])

    assert orch._selector.allows(retired) is False
    with pytest.raises(PolicyViolationError):
        await orch.client.call(retired, "hello")
    assert sent == []


async def test_monitor_policy_never_blocks(make):
    orch, _sent = make()
    orch._run_ctx.active_policies = PolicySet(
        global_policies=[Policy(name="watch", enforcement_mode=EnforcementMode.MONITOR)]
    )

    orch._c.policy_guard.enforce("vendor/model-without-a-profile")


@pytest.mark.parametrize("vendor", ["mistralai", "poolside", "meituan", "thinkingmachines"])
def test_vendor_can_be_named_in_a_policy(vendor):
    models = [m for m in Model if m.value.startswith(vendor + "/")]

    assert models
    assert {get_provider(m) for m in models} == {vendor}


@pytest.mark.parametrize("field", ["blocked_providers", "allowed_providers"])
def test_unknown_provider_in_a_project_file_is_an_error(field, tmp_path):
    with pytest.raises(ValueError, match="kimi"):
        _parse_policy({"name": "p", field: ["kimi"]}, tmp_path / "x.yaml")


# ── Health ───────────────────────────────────────────────────────────────────


async def _trip(orch, model: Model) -> None:
    await orch._record_failure(model, Exception("404 not found"))


async def test_reviewer_obeys_policy_and_health(make):
    orch, _sent = make()
    critique = next(s for s in _stages(orch) if type(s).__name__ == "CritiqueStage")
    author = orch._selector.select(TaskType.CODE_GEN)
    pick = lambda: critique._get_reviewer_fn(author, TaskType.CODE_GEN)  # noqa: E731

    first = pick()
    await _trip(orch, first)
    second = pick()
    assert second not in (None, first)

    orch._run_ctx.active_policies = PolicySet(global_policies=[_block(get_provider(second))])
    assert pick() is not None
    assert get_provider(pick()) != get_provider(second)


def _stages(orch):
    return orch._pipeline_executor._pipeline._stages


async def test_tripped_models_are_still_tried_when_no_other_is_permitted(make):
    orch, _sent = make({"t": _task()})
    only = PolicySet(global_policies=[Policy(name="p", allowed_providers=["minimax"])])
    for model in Model:
        if get_provider(model) == "minimax":
            await _trip(orch, model)
    orch._run_ctx.active_policies = only

    assert get_provider(orch._selector.decomposition_model("d")) == "minimax"
    state = await orch.run_job(_spec(only))

    # A judge that cannot be called scores a flat 0.5.
    assert state.results["t"].score > 0.9


async def test_tripped_model_is_tried_again_after_a_while(make, monkeypatch):
    from orchestrator.application import model_health_tracker as module

    orch, _sent = make()
    model = orch._selector.select(TaskType.CODE_GEN)
    now = [1000.0]
    monkeypatch.setattr(module.time, "monotonic", lambda: now[0])
    await _trip(orch, model)
    assert orch._selector.select(TaskType.CODE_GEN) != model

    now[0] += module.ModelHealthTracker.TRIP_TTL_SECONDS + 1
    assert orch._selector.select(TaskType.CODE_GEN) == model

    await _trip(orch, model)
    assert orch._selector.select(TaskType.CODE_GEN) != model


async def test_tripped_fallback_is_skipped(make):
    task = _task()
    orch, sent = make({"t": task})
    first = next(m for m in FALLBACK_CHAIN if get_provider(m) == "openai")
    tripped = FALLBACK_CHAIN[first]
    task.preferred_model = first
    await _trip(orch, tripped)
    answer = orch.client._dispatch

    async def dispatch(*, model_id, **kwargs):
        if model_id == first.value:
            raise RuntimeError("503")
        return await answer(model_id=model_id, **kwargs)

    orch.client._dispatch = dispatch

    state = await orch.run_job(_spec(PolicySet()))

    assert state.results["t"].status == TaskStatus.COMPLETED
    assert not [p for m, p in sent if m == tripped and p.startswith("explain t")]


# ── Resume ───────────────────────────────────────────────────────────────────


async def _interrupt(make, db, policies: PolicySet) -> None:
    """Start a two-task project and cancel the whole run during its second task."""
    orch, _sent = make({"one": _task("one"), "two": _task("two", dependencies=["one"])}, db)
    answer = orch.client._dispatch

    async def dispatch(*, messages, **kwargs):
        if "explain two" in messages[-1]["content"]:
            run.cancel()
            await asyncio.sleep(60)
        return await answer(messages=messages, **kwargs)

    orch.client._dispatch = dispatch
    run = asyncio.create_task(orch.run_project("d", "c", project_id="p", policy_set=policies))
    with pytest.raises(asyncio.CancelledError):
        await run
    await orch.state_mgr.close()


@pytest.mark.parametrize("scope", ["global", "node"])
async def test_resumed_project_keeps_its_policies(make, tmp_path, scope):
    db = tmp_path / "shared.db"
    orch, sent = make(db=db)
    blocked = _top_provider(orch)
    rules = [_block(blocked)]
    policies = (
        PolicySet(global_policies=rules)
        if scope == "global"
        else PolicySet(node_policies={"two": rules})
    )
    await _interrupt(make, db, policies)

    state = await orch.run_project("d", "c", project_id="p")

    assert state.results["two"].status == TaskStatus.COMPLETED
    assert sent
    assert blocked not in {get_provider(m) for m, _ in sent}
    assert (await orch.state_mgr.load_project("p")).policies == policies


async def test_policies_given_on_resume_replace_the_saved_ones(make, tmp_path):
    db = tmp_path / "shared.db"
    orch, sent = make(db=db)
    top = _top_provider(orch)
    await _interrupt(make, db, PolicySet(global_policies=[_block(top)]))
    new = PolicySet(global_policies=[_block("mistralai")])

    await orch.run_project("d", "c", project_id="p", policy_set=new)

    assert top in {get_provider(m) for m, _ in sent}
    assert (await orch.state_mgr.load_project("p")).policies == new


async def test_empty_policy_set_does_not_lift_the_saved_policies(make, tmp_path):
    db = tmp_path / "shared.db"
    orch, sent = make(db=db)
    blocked = _top_provider(orch)
    await _interrupt(make, db, PolicySet(global_policies=[_block(blocked)]))

    await orch.run_project("d", "c", project_id="p", policy_set=PolicySet())

    assert sent
    assert blocked not in {get_provider(m) for m, _ in sent}


async def test_project_that_starts_over_keeps_its_policies(make, tmp_path):
    """A saved project with a status that is not resumable runs again from the beginning."""
    db = tmp_path / "shared.db"
    orch, sent = make({"t": _task()}, db)
    blocked = _top_provider(orch)
    failed = _state(PolicySet(global_policies=[_block(blocked)]))
    failed.status = ProjectStatus.SYSTEM_FAILURE
    await orch.state_mgr.save_project("p", failed)

    state = await orch.run_project("d", "c", project_id="p")

    assert state.results["t"].status == TaskStatus.COMPLETED
    assert blocked not in {get_provider(m) for m, _ in sent}
    assert state.policies == failed.policies


def _state(policies: PolicySet | None) -> ProjectState:
    return ProjectState("d", "c", Budget(max_usd=1), policies=policies)


def test_every_policy_field_survives_saving():
    policy = Policy(
        name="all",
        allowed_providers=["openai"],
        blocked_providers=["nvidia"],
        allowed_regions=["eu"],
        blocked_models=[Model.GPT_4O],
        allow_training_on_output=False,
        pii_allowed=False,
        max_cost_per_task_usd=1.0,
        max_latency_ms=2.0,
        enforcement_mode=EnforcementMode.SOFT,
        rate_limit=RateLimit(calls_per_minute=3),
    )
    saved = PolicySet(global_policies=[policy], node_policies={"t": [Policy(name="n")]})

    loaded = _state_from_dict(json.loads(json.dumps(_state_to_dict(_state(saved))))).policies

    assert loaded == saved
    assert loaded.global_policies[0].enforcement_mode is EnforcementMode.SOFT


def test_state_saved_before_policies_were_stored_still_loads():
    old = _state_to_dict(_state(None))
    old.pop("policies", None)

    assert _state_from_dict(old).policies is None


async def _save_unreadable_policies(path) -> None:
    manager = StateManager(path)
    await manager.save_project("p", _state(PolicySet(global_policies=[_block("openai")])))
    db = await manager._get_conn()
    await db.execute("UPDATE projects SET state = replace(state, 'blocked_providers', 'renamed')")
    await db.commit()
    await manager.close()


async def test_project_with_unreadable_policies_is_not_resumed(make, tmp_path):
    db = tmp_path / "shared.db"
    await _save_unreadable_policies(db)
    orch, sent = make(db=db)

    with pytest.raises(PolicyError, match="policies"):
        await orch.run_project("d", "c", project_id="p")
    assert sent == []


async def test_resume_command_explains_unreadable_policies(make, tmp_path, monkeypatch, capsys):
    from orchestrator.entrypoints import cli_dispatch

    db = tmp_path / "shared.db"
    await _save_unreadable_policies(db)
    orch, sent = make(db=db)
    monkeypatch.setattr(cli_dispatch, "Orchestrator", lambda **_k: orch)
    monkeypatch.setattr(cli_dispatch, "_build_tracing_cfg", lambda _a: None)

    with pytest.raises(SystemExit) as stopped:
        await cli_dispatch._async_resume(
            argparse.Namespace(resume="p", budget=5, time=60, concurrency=1, output_dir=None)
        )

    assert stopped.value.code == 1
    assert "policies" in capsys.readouterr().err
    assert sent == []
