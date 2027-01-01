"""Regression tests: the kill switch stops every way of starting paid work (DA-08)."""

from __future__ import annotations

import asyncio
import sys
from importlib import import_module

import pytest

from orchestrator.application.conversation_agent import ConversationAgent, ConversationTurn
from orchestrator.budget import Budget
from orchestrator.dashboard_core import chat_view
from orchestrator.engine import Orchestrator
from orchestrator.entrypoints import cli_dispatch
from orchestrator.infrastructure.cache import DiskCache
from orchestrator.infrastructure.state import StateManager
from orchestrator.kanban.board import KanbanBoard
from orchestrator.kanban.dispatcher import KanbanDispatcher
from orchestrator.models import Task, TaskType
from orchestrator.policy import JobSpec, PolicySet
from orchestrator.safety import guardrails
from orchestrator.security import ws_origin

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

    # The message reaches chat and API clients, so it must not show a server path.
    assert str(kill_file.parent) not in str(refused.value)
    # An open connection or a running background task keeps the process alive.
    assert orch.state_mgr._conn is None
    assert asyncio.all_tasks() == before


def test_a_start_just_after_the_switch_is_turned_on_is_refused(kill_file):
    kill_file.unlink()
    guardrails.refuse_if_killed()  # also fills the 5 second cache
    kill_file.touch()

    with pytest.raises(RuntimeError, match="Kill switch is active"):
        guardrails.refuse_if_killed()


async def test_kanban_keeps_its_cards_while_the_switch_is_on(kill_file, tmp_path):
    board = KanbanBoard(tmp_path / "kanban.db")
    await board.enqueue('{"description": "build a thing"}')
    dispatcher = KanbanDispatcher(board)

    with pytest.raises(RuntimeError, match="Kill switch is active"):
        await dispatcher.run_once()

    assert [card.status for card in await board.list_tasks()] == ["todo"]


class _Socket:
    """A browser that sends one chat message. ``on_receive`` runs just before it."""

    headers: dict[str, str] = {}

    def __init__(self, on_receive=lambda: None):
        self.sent = []
        self._on_receive = on_receive

    async def accept(self):
        pass

    async def send_json(self, data):
        self.sent.append(data)

    async def receive_text(self):
        self._on_receive()
        return '{"type": "message", "text": "build me a thing"}'


@pytest.mark.parametrize("turned_on", ["before the chat", "during the chat"])
async def test_kill_switch_stops_the_dashboard_chat(turned_on, kill_file, monkeypatch):
    async def start(_self):
        return ConversationTurn(role="agent", content="hello")

    async def process_turn(_self, _text):
        pytest.fail("a model was called while the kill switch was on")

    monkeypatch.setattr(ws_origin, "check_ws_origin", lambda _headers: True)
    monkeypatch.setattr("orchestrator.api_clients.UnifiedClient", lambda **_k: None)
    monkeypatch.setattr("orchestrator.cache.DiskCache", lambda: None)
    monkeypatch.setattr(ConversationAgent, "start", start)
    monkeypatch.setattr(ConversationAgent, "process_turn", process_turn)
    socket = _Socket()
    if turned_on == "during the chat":
        kill_file.unlink()
        socket = _Socket(on_receive=kill_file.touch)

    await chat_view.handle_chat_websocket(socket)

    assert socket.sent[-1]["type"] == "error"
    assert "Kill switch is active" in socket.sent[-1]["text"]
    assert len(socket.sent) == (2 if turned_on == "during the chat" else 1)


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
