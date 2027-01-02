"""Each job gets a live, priced model, with room to think, from one place."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.domain import step_models
from orchestrator.domain.model_registry import ModelRegistry
from orchestrator.domain.no_train_models import NO_TRAIN_MODEL_IDS
from orchestrator.domain.reasoning_room import (
    REASONING_MIN_TIMEOUT_SECONDS,
    REASONING_ROOM_TOKENS,
    THINKS_BY_DEFAULT,
    with_reasoning_room,
)
from orchestrator.engine_core.stages.generate import GenerateStage
from orchestrator.engine_core.utilities import _select_reviewer
from orchestrator.infrastructure.llm_client import UnifiedClient
from orchestrator.models import (
    COST_TABLE,
    ROUTING_TABLE,
    Model,
    TaskType,
    estimate_cost,
    get_provider,
)

pytestmark = pytest.mark.unit

SNAPSHOT = Path(__file__).resolve().parents[2] / "openrouter_models.json"
TEXT_TASKS = [t for t in ROUTING_TABLE if t not in (TaskType.IMAGE_GEN, TaskType.VIDEO_GEN)]


@pytest.fixture(scope="module")
def catalogue():
    return {e["id"]: e for e in json.loads(SNAPSHOT.read_text(encoding="utf-8"))["data"]}


@pytest.mark.parametrize("task", TEXT_TASKS)
def test_text_routes_list_no_retired_model(task):
    assert not [m.value for m in ROUTING_TABLE[task] if m.value in ModelRegistry.UNAVAILABLE_MODELS]


@pytest.mark.parametrize("task", TEXT_TASKS)
def test_lead_is_live_and_a_no_training_model_follows_closely(task, catalogue):
    assert ROUTING_TABLE[task][0].value in catalogue
    assert any(m.value in NO_TRAIN_MODEL_IDS for m in ROUTING_TABLE[task][:2])


@pytest.mark.parametrize("task", [TaskType.CODE_GEN, TaskType.CODE_REVIEW, TaskType.REASONING])
def test_critic_comes_from_another_vendor(task):
    writer = ROUTING_TABLE[task][0]
    assert get_provider(_select_reviewer(writer, task)) != get_provider(writer)


def test_code_is_written_critiqued_and_scored_by_three_vendors():
    writer = ROUTING_TABLE[TaskType.CODE_GEN][0]
    critic = _select_reviewer(writer, TaskType.CODE_GEN)
    judge = ROUTING_TABLE[TaskType.EVALUATE][0]
    assert len({get_provider(m) for m in (writer, critic, judge)}) == 3


def test_steps_before_the_tasks_run_under_a_no_training_policy():
    for model in (
        step_models.ARCHITECTURE_MODEL,
        step_models.ARCHITECTURE_REVIEW_MODEL,
        step_models.ASSUMPTION_MODEL,
        step_models.DECOMPOSITION_MODELS[1],
    ):
        assert model.value in NO_TRAIN_MODEL_IDS


def test_registry_has_no_second_opinion_on_prices():
    assert all(ModelRegistry.get_cost(m.value) == cost for m, cost in COST_TABLE.items())


def test_reasoning_list_matches_the_catalogue(catalogue):
    """For every model that could be called, in both directions."""
    for model in Model:
        entry = catalogue.get(model.value)
        if entry is None:
            continue
        reasoning = entry.get("reasoning") or {}
        thinks = bool(reasoning.get("mandatory") or reasoning.get("default_enabled"))
        assert (model.value in THINKS_BY_DEFAULT) == thinks, model.value


def test_room_is_added_only_for_models_that_think():
    judge = ROUTING_TABLE[TaskType.EVALUATE][0].value
    assert with_reasoning_room(judge, 300) == 300 + REASONING_ROOM_TOKENS
    assert with_reasoning_room(Model.GPT_4O_MINI.value, 300) == 300


async def test_client_sends_the_room(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    client = UnifiedClient()
    create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hi"))],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )
    )
    raw = MagicMock()
    raw.client.with_options.return_value.chat.completions.create = create
    monkeypatch.setattr(client, "_get_client_for_model", AsyncMock(return_value=raw))

    await client.call(
        ROUTING_TABLE[TaskType.EVALUATE][0], "score", max_tokens=300, timeout=60, bypass_cache=True
    )
    assert create.await_args.kwargs["max_tokens"] == 300 + REASONING_ROOM_TOKENS
    assert create.await_args.kwargs["timeout"] == REASONING_MIN_TIMEOUT_SECONDS


def test_budget_holds_enough_for_the_thinking_too():
    model = Model.CLAUDE_SONNET_5_6
    held = GenerateStage._estimate_call_cost(model, 1000, "", "")
    assert held == pytest.approx(estimate_cost(model, 0, 1000 + REASONING_ROOM_TOKENS))


def test_agents_and_reasoning_phases_follow_the_routing():
    from orchestrator.agent_model_registry import AGENT_MODELS
    from orchestrator.phase_aware_models import PhaseType
    from orchestrator.reasoning.ara_pipelines import MultiPerspectivePipeline

    for entry in AGENT_MODELS.values():
        assert entry.budget == ROUTING_TABLE[entry.task_type][0]

    pipeline = MultiPerspectivePipeline(client=MagicMock())
    code = TaskType.CODE_GEN
    lead = ROUTING_TABLE[code][0]
    assert pipeline._get_model_for_phase(PhaseType.GENERATION, code) == lead
    assert pipeline._get_model_for_phase(PhaseType.CRITIQUE, code) == _select_reviewer(lead, code)
    assert (
        pipeline._get_model_for_phase(PhaseType.EVALUATION, code)
        == ROUTING_TABLE[TaskType.EVALUATE][0]
    )


def test_agents_and_reasoning_phases_skip_models_the_policy_refuses():
    from orchestrator.agent_model_registry import get_default_model_preferences
    from orchestrator.agents.base import AgentRole
    from orchestrator.phase_aware_models import PhaseType
    from orchestrator.reasoning.ara_pipelines import MultiPerspectivePipeline

    client = UnifiedClient()
    client._openrouter_api_key = "k"
    client.policy_allows = lambda model: model.value in NO_TRAIN_MODEL_IDS
    task = TaskType.REASONING
    assert not client.allows(ROUTING_TABLE[task][0])

    pipeline = MultiPerspectivePipeline(client=client)
    for phase in PhaseType:
        assert client.allows(pipeline._get_model_for_phase(phase, task)), phase
    assert client.allows(
        get_default_model_preferences(AgentRole.ARCHITECT, allows=client.allows)[task]
    )


def test_test_first_phases_follow_the_routing():
    from orchestrator.quality.tdd_config import TDDModelConfig, get_tdd_profile

    for tier in ("budget", "balanced", "premium"):
        models = get_tdd_profile(tier).get_all_models(tier)
        assert models["implementation"] == ROUTING_TABLE[TaskType.CODE_GEN][0].value
        assert models["test_review"] == ROUTING_TABLE[TaskType.CODE_REVIEW][0].value
    assert TDDModelConfig(implementation="a/b").get_model("implementation", "premium") == "a/b"


# Files that may name a model outside domain/ and models.py, and why.
MAY_NAME_MODELS = {
    "analysis/competitive.py",  # benchmark figures per model
    "analysis/pareto_frontier.py",  # latency figures per model
    "model_selector.py",  # tier per model, last-resort model
    "application/critique_cycle.py",  # a timeout for one model
    "infrastructure/video_client.py",  # media
    "generators/website_generator.py",  # media
    # A stand-in for a result that no model produced, or for an unknown name:
    "application/executor.py",
    "application/policy_guard.py",
    "application/task_executor.py",
    "control_plane.py",
    "engine_core/pipeline.py",
    "engine_core/pipeline_runner.py",
    "infrastructure/state.py",
    "infrastructure/state_migration.py",
    "reasoning/ara_integration.py",
    "reasoning/ara_pipelines.py",
}


def test_no_other_module_names_a_model():
    import ast

    package = SNAPSHOT.parent / "orchestrator"
    ids = {model.value for model in Model}
    found = set()
    for path in package.rglob("*.py"):
        name = path.relative_to(package).as_posix()
        if name == "models.py" or name.startswith(("domain/", "_vendor/")):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            member = (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "Model"
                and node.attr in Model.__members__
            )
            if member or (isinstance(node, ast.Constant) and node.value in ids):
                found.add(name)
    assert found <= MAY_NAME_MODELS, "name the model in domain/step_models.py or routing.json"
    assert found >= MAY_NAME_MODELS, "remove the entries that no longer name a model"
