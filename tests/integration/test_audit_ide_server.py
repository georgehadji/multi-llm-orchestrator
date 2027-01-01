"""The IDE server: regression tests for plan PR 10.

Covers audit findings DA-13, DA-35, DA-36, DA-48 and DA-51.
"""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from orchestrator.ide_backend import auth, security
from orchestrator.ide_backend import session_manager as sessions
from orchestrator.ide_backend.server import create_app
from orchestrator.ide_backend.websocket_manager import reset_connection_manager

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    for name in (auth.AUTH_REQUIRED_ENV, security.ALLOWED_ORIGINS_ENV, security.ALLOW_REMOTE_ENV):
        monkeypatch.delenv(name, raising=False)
    sessions.reset_session_manager()
    reset_connection_manager()
    sessions.get_session_manager(tmp_path)
    yield tmp_path
    sessions.reset_session_manager()
    reset_connection_manager()


# The test client names the host "testserver" on a WebSocket unless told otherwise.
_WS = "ws://127.0.0.1"


def _client(**bind) -> TestClient:
    port = bind.get("port", 8765)
    return TestClient(
        create_app(**bind), base_url=f"http://127.0.0.1:{port}", raise_server_exceptions=False
    )


def _new_session(client: TestClient, **settings) -> str:
    return client.post("/api/sessions", json=settings).json()["session"]["id"]


def _update(client: TestClient, sid: str, data) -> dict:
    """Send one settings update over the WebSocket and return the reply."""
    with client.websocket_connect(f"{_WS}/ws/{sid}") as ws:
        ws.receive_json()
        ws.send_text(json.dumps({"event": "session_update", "data": data}))
        ws.send_json({"event": "ping", "data": {}})
        return ws.receive_json()


# ── DA-13: settings changed over the WebSocket ───────────────────────────────


def test_mode_change_over_websocket_keeps_the_session_usable(store):
    client = _client()
    sid = _new_session(client)

    reply = _update(client, sid, {"mode": "plan", "autonomy": "max", "budget": "2.5"})

    assert reply["event"] == "session_state"
    answer = client.get(f"/api/sessions/{sid}")
    assert answer.status_code == 200
    assert answer.json()["session"]["settings"]["mode"] == "plan"
    assert answer.json()["session"]["budget"]["total"] == 2.5
    saved = json.loads((store / f"{sid}.json").read_text())
    assert saved["settings"]["autonomy"] == "max"


async def test_unknown_mode_changes_nothing(store):
    manager = sessions.SessionManager(store)
    session = await manager.create_session()

    with pytest.raises(ValueError):
        await manager.update_session(session.id, model="opus", mode="nonsense")

    assert (session.model, session.mode) == ("auto", sessions.SessionMode.BUILD)


# ── DA-48: what a restart keeps ──────────────────────────────────────────────


async def test_settings_survive_a_restart(store):
    created = await sessions.SessionManager(store).create_session(
        mode="chat", autonomy="max", model="opus"
    )

    loaded = await sessions.SessionManager(store).get_session(created.id)

    for name in ("mode", "autonomy", "model", "created_at"):
        assert getattr(loaded, name) == getattr(created, name)
    assert loaded.to_dict()["settings"] == created.to_dict()["settings"]


async def test_each_session_has_its_own_creation_time(store, monkeypatch):
    manager = sessions.SessionManager(store)
    first = await manager.create_session()

    class Later(sessions.datetime):
        @classmethod
        def now(cls, tz=None):
            return cls.fromtimestamp(first.created_at + 60)

    monkeypatch.setattr(sessions, "datetime", Later)
    second = await manager.create_session()

    assert second.created_at - first.created_at == pytest.approx(60)


async def test_session_saved_without_a_creation_time_still_loads(store):
    created = await sessions.SessionManager(store).create_session()
    path = store / f"{created.id}.json"
    data = json.loads(path.read_text())
    data.pop("created_at", None)
    path.write_text(json.dumps(data))

    loaded = await sessions.SessionManager(store).get_session(created.id)

    assert loaded.created_at == pytest.approx(path.stat().st_mtime)


# ── DA-36: DNS rebinding ─────────────────────────────────────────────────────


@pytest.mark.parametrize("bind", [{}, {"host": "127.0.0.1", "port": 9000}, {"host": "localhost"}])
def test_request_with_a_foreign_host_header_is_refused(bind):
    client = _client(**bind)

    def status(host: str) -> int:
        return client.get("/api/sessions", headers={"host": host}).status_code

    assert status("evil.example") == 400
    assert status("127.0.0.1.evil.example:9000") == 400
    assert status("127.0.0.1:9000") == 200
    assert status("localhost") == 200
    assert status("[::1]:9000") == 200  # "localhost" may be bound on IPv6 as well


def test_websocket_with_a_foreign_host_header_is_refused():
    client = _client()
    sid = _new_session(client)

    with pytest.raises(WebSocketDisconnect) as refused:
        with client.websocket_connect(f"{_WS}/ws/{sid}", headers={"host": "evil.example"}) as ws:
            ws.receive_json()

    assert refused.value.status_code == 400


def test_a_named_origin_may_also_be_the_host(monkeypatch):
    monkeypatch.setenv(security.ALLOWED_ORIGINS_ENV, "https://ide.example.com")
    client = _client()

    for host, status in (("ide.example.com", 200), ("evil.example", 400)):
        assert client.get("/api/sessions", headers={"host": host}).status_code == status


def test_a_remote_server_answers_to_its_own_name():
    client = _client(host="0.0.0.0")

    assert client.get("/health", headers={"host": "my-box.lan"}).status_code == 200


# ── DA-35: the port in use ───────────────────────────────────────────────────


def test_the_page_served_on_a_custom_port_may_connect():
    client = _client(host="127.0.0.1", port=9000)
    sid = _new_session(client)

    for host in ("localhost", "127.0.0.1"):
        origin = {"origin": f"http://{host}:9000"}
        with client.websocket_connect(f"{_WS}/ws/{sid}", headers=origin) as ws:
            assert ws.receive_json()["event"] == "session_state"
        allowed = client.get("/api/sessions", headers=origin).headers
        assert allowed["access-control-allow-origin"] == origin["origin"]

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            f"{_WS}/ws/{sid}", headers={"origin": "http://localhost:9001"}
        ):
            pass


@pytest.mark.parametrize(
    ("port", "origin"),
    [(8765, "http://localhost:3000"), (80, "http://localhost"), (80, "http://127.0.0.1")],
    ids=["vite dev server", "port 80 by name", "port 80 by address"],
)
def test_origins_a_browser_really_sends(port, origin):
    client = _client(port=port)
    sid = _new_session(client)

    with client.websocket_connect(f"{_WS}/ws/{sid}", headers={"origin": origin}) as ws:
        assert ws.receive_json()["event"] == "session_state"


@pytest.mark.parametrize("origin", ["http://*", "http://*:8765", "https://*.example.com"])
def test_an_origin_with_a_wildcard_is_refused(monkeypatch, origin):
    monkeypatch.setenv(security.ALLOWED_ORIGINS_ENV, f"https://ide.example.com,{origin}")

    with pytest.raises(security.InsecureBindError, match="wildcard"):
        create_app()


def test_server_passes_its_address_to_the_app(monkeypatch):
    import uvicorn

    from orchestrator.ide_backend import server

    served = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.update(app=app, **kw))

    server.run_ide_server(port=9000)

    client = TestClient(served["app"], base_url="http://127.0.0.1:9000")
    answer = client.get("/health", headers={"origin": "http://127.0.0.1:9000"})
    assert answer.headers["access-control-allow-origin"] == "http://127.0.0.1:9000"
    assert client.get("/health", headers={"host": "evil.example"}).status_code == 400


# ── DA-52: the option that could never work ──────────────────────────────────


def test_launcher_starts_the_server_and_offers_no_reload(monkeypatch, capsys):
    from orchestrator.ide_backend import launch, server

    started = {}
    monkeypatch.setattr(server, "run_ide_server", lambda **kw: started.update(kw))

    monkeypatch.setattr("sys.argv", ["launch", "--no-frontend", "--port", "9000"])
    launch.main()
    assert started == {"host": "127.0.0.1", "port": 9000, "frontend_path": None}

    monkeypatch.setattr("sys.argv", ["launch", "--help"])
    with pytest.raises(SystemExit):
        launch.main()
    assert "--reload" not in capsys.readouterr().out


# ── DA-51: settings that make no sense ───────────────────────────────────────

_BAD = [
    {"mode": "nonsense"},
    {"mode": None},
    {"autonomy": "nonsense"},
    {"budget": float("nan")},
    {"budget": "nan"},
    {"budget": float("inf")},
    {"budget": -1},
]


@pytest.mark.parametrize("settings", _BAD, ids=str)
def test_bad_settings_are_refused_by_the_route(settings):
    answer = _client().post(
        "/api/sessions", content=json.dumps(settings), headers={"content-type": "application/json"}
    )

    assert answer.status_code == 422
    assert answer.json()["detail"][0]["loc"] == ["body", *settings]


@pytest.mark.parametrize("settings", [*_BAD, "text"], ids=str)
def test_bad_settings_are_refused_over_the_websocket(settings):
    client = _client()
    sid = _new_session(client)

    reply = _update(client, sid, settings)

    assert (reply["event"], reply["data"]["code"]) == ("error", "invalid_settings")
    session = client.get(f"/api/sessions/{sid}").json()["session"]
    assert session["settings"] == {"mode": "build", "autonomy": "standard", "model": "auto"}
    assert session["budget"]["total"] == 5.0


def test_settings_ignore_case():
    client = _client()
    sid = _new_session(client, mode="PLAN")

    assert client.get(f"/api/sessions/{sid}").json()["session"]["settings"]["mode"] == "plan"
    assert _update(client, sid, {"autonomy": "MAX"})["event"] == "session_state"
