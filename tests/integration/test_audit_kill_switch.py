"""Regression tests: the kill switch stops every way of starting paid work (DA-08)."""

from __future__ import annotations

import asyncio
import sys
from importlib import import_module

import pytest

from orchestrator.budget import Budget
from orchestrator.engine import Orchestrator
from orchestrator.entrypoints import cli_dispatch
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import Task, TaskType
from orchestrator.policy import JobSpec, PolicySet
from orchestrator.safety import guardrails

pytestmark = pytest.mark.integration


@pytest.fixture
def kill_file(tmp_path, monkeypatch):
    """Turn the kill switch on through a real file, away from the user's own state."""
    path = tmp_path / "kill"
    path.touch()
    config = guardrails.GuardrailConfig(
        kill_switch_file=str(path), force_kill_file=str(tmp_path / "force_kill")
    )
    monkeypatch.setattr(guardrails, "_guardrails", guardrails.ProductionGuardrails(config))
    return path


@pytest.fixture
async def orch(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    engine = Orchestrator(
        budget=Budget(max_usd=5),
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
    )

    async def no_call(**_k):
        pytest.fail("a model was called while the kill switch was on")

    engine.client._dispatch = no_call
    yield engine
    await engine.state_mgr.close()
    await engine.cache.close()


async def _drain(stream):
    async for _ in stream:
        pass


STARTS = {
    "context_manager": lambda o, _repo: o.__aenter__(),
    "run_project": lambda o, _repo: o.run_project("build a thing", "works", "p"),
    "run_project_with_tasks": lambda o, _repo: o.run_project_with_tasks(
        "build a thing", "works", {"t": Task(id="t", type=TaskType.REASONING, prompt="x")}, "p"
    ),
    "run_project_streaming": lambda o, _repo: _drain(
        o.run_project_streaming("build a thing", "works", "p")
    ),
    "run_job": lambda o, _repo: o.run_job(
        JobSpec(
            project_description="build a thing",
            success_criteria="works",
            budget=Budget(max_usd=5),
            policy_set=PolicySet(),
        )
    ),
    "dry_run": lambda o, _repo: o.dry_run("build a thing", "works"),
    "modify_codebase": lambda o, repo: o.modify_codebase(repo, "rename a thing"),
}


@pytest.mark.parametrize("start", STARTS.values(), ids=STARTS.keys())
async def test_kill_switch_stops_the_engine_before_it_opens_anything(
    start, orch, kill_file, tmp_path
):
    before = asyncio.all_tasks()

    with pytest.raises(RuntimeError, match="Kill switch is active") as refused:
        await start(orch, tmp_path)

    assert str(kill_file) in str(refused.value)
    # An open connection or a running background task keeps the process alive.
    assert orch.state_mgr._conn is None
    assert asyncio.all_tasks() == before


def _run_cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["orchestrator", *argv])
    cli_dispatch.run()


@pytest.mark.parametrize(
    "argv",
    [
        ("--project", "build a thing", "--criteria", "works"),
        ("--project", "build a thing", "--criteria", "works", "--dry-run"),
        ("--project", "build a thing", "--criteria", "works", "--visualize", "ascii"),
        ("--resume", "p"),
        ("--file", "project.yaml"),
        ("--from-speckit", "specs"),
    ],
    ids=["new", "dry-run", "visualize", "resume", "file", "speckit"],
)
def test_kill_switch_stops_the_main_commands(argv, kill_file, monkeypatch, capsys):
    monkeypatch.setattr(
        cli_dispatch.asyncio, "run", lambda coro: (coro.close(), pytest.fail("the command started"))
    )

    with pytest.raises(SystemExit) as stopped:
        _run_cli(monkeypatch, *argv)

    assert stopped.value.code == 1
    assert "ERROR: Kill switch is active" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("module", "argv"),
    [
        ("agent", ("agent", "-i", "x")),
        ("analyze", ("analyze", "--path", ".")),
        ("build", ("build", "-d", "x")),
        ("chat", ("chat",)),
        ("codebase", ("modify", "--repo", ".", "--objective", "x")),
        ("slash", ("slash", "/help")),
        ("website", ("website", "-d", "x")),
        ("website_batch", ("website-batch", "m.json")),
    ],
)
def test_kill_switch_stops_the_subcommands_that_call_models(
    module, argv, kill_file, monkeypatch, capsys
):
    command = import_module(f"orchestrator.commands.{module}")
    monkeypatch.setattr(command, "execute", lambda _args: pytest.fail("the command started"))

    with pytest.raises(SystemExit) as stopped:
        _run_cli(monkeypatch, *argv)

    assert stopped.value.code == 1
    assert "ERROR: Kill switch is active" in capsys.readouterr().err


def test_commands_that_call_no_model_still_work(kill_file, monkeypatch):
    command = import_module("orchestrator.commands.cache_stats")
    ran = []
    monkeypatch.setattr(command, "execute", ran.append)

    _run_cli(monkeypatch, "cache-stats")

    assert len(ran) == 1
