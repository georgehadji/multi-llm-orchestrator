"""Two chat messages in flight on one IDE session keep their own replies (DA-54)."""

from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from orchestrator.ide_backend.session_manager import ChatMessage, SessionManager
from orchestrator.ide_backend.websocket import handlers
from orchestrator.ide_backend.websocket.handlers import setup_websocket_handlers

pytestmark = pytest.mark.unit


class _Connections:
    def __init__(self, socket: object, session_id: str) -> None:
        self._connection_sessions = {socket: session_id}
        self.handlers: dict = {}
        self.send_to_client = AsyncMock()
        self.send_to_session = AsyncMock()

    def register_handler(self, name):
        return lambda handler: self.handlers.setdefault(name, handler)


async def test_overlapping_messages_each_get_their_reply(tmp_path, monkeypatch):
    manager = SessionManager(tmp_path)
    session = await manager.create_session()
    socket = object()
    connections = _Connections(socket, session.id)
    setup_websocket_handlers(connections, manager)
    send = connections.handlers["chat_message"]

    # Hold both replies at the same pause, so each has its "thinking" message in
    # the list before either one finishes.
    barrier: asyncio.Queue = asyncio.Queue()

    async def pause(_seconds):
        release = asyncio.Event()
        await barrier.put(release)
        await release.wait()

    monkeypatch.setattr(handlers.asyncio, "sleep", pause)
    replies = [asyncio.create_task(send({"message": text}, socket)) for text in ("first", "second")]
    for _step in range(2):
        waiting = [await barrier.get(), await barrier.get()]
        for release in waiting:
            release.set()
    await asyncio.gather(*replies)

    messages = (await manager.get_session(session.id)).messages
    assert [m.thinking for m in messages] == [False] * 4
    answers = [m.content for m in messages if m.role == "assistant"]
    assert sum('"first' in a for a in answers) == 1
    assert sum('"second' in a for a in answers) == 1

    # The client shows exactly the list it is sent, so the last update holds them all.
    last = connections.send_to_session.await_args.args[2]["messages"]
    assert [m["content"] for m in last] == [m.content for m in messages]


async def test_replace_message_needs_a_known_id(tmp_path):
    manager = SessionManager(tmp_path)
    session = await manager.create_session()
    await manager.add_message(session.id, ChatMessage(role="user", content="hello"))

    new = ChatMessage(role="assistant", content="new")
    assert await manager.replace_message(session.id, "unknown", new) is False
    assert await manager.replace_message("unknown", "unknown", new) is False
    assert [m.content for m in session.messages] == ["hello"]


async def test_session_saved_before_messages_had_ids_still_loads(tmp_path):
    manager = SessionManager(tmp_path)
    session = await manager.create_session()
    for text in ("one", "two"):
        await manager.add_message(session.id, ChatMessage(role="user", content=text))
    path = tmp_path / f"{session.id}.json"
    saved = json.loads(path.read_text())
    for message in saved["messages"]:
        del message["id"]
    path.write_text(json.dumps(saved))

    loaded = await SessionManager(tmp_path).get_session(session.id)

    assert [m.content for m in loaded.messages] == ["one", "two"]
    assert len({m.id for m in loaded.messages}) == 2
