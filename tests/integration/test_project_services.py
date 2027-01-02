"""A project that needs Redis is checked next to one, and never blamed for a missing server."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from orchestrator.application.project_finisher import ProjectFinisher
from orchestrator.application.project_services import needed_services, service_settings
from orchestrator.budget import Budget
from orchestrator.infrastructure.sandboxes.docker_sandbox import _docker_available
from orchestrator.infrastructure.sandboxes.project_probe import DockerProjectProbe
from orchestrator.project_mgmt.planned import write_planned_project

from .test_third_trial_faults import _state

pytestmark = pytest.mark.integration
needs_docker = pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")

CHAT = {
    "app/config.py": """
import os
REDIS_URL = os.getenv("REDIS_URL", "redis://redis:6379/2")
""",
    "app/main.py": """
from contextlib import asynccontextmanager

import redis.asyncio as redis
from fastapi import FastAPI

from app.config import REDIS_URL


@asynccontextmanager
async def lifespan(app):
    client = redis.from_url(REDIS_URL)
    await client.ping()
    yield
    await client.aclose()


app = FastAPI(lifespan=lifespan)
""",
    "tests/test_bus.py": """
import redis

from app.config import REDIS_URL


def test_a_message_arrives():
    client = redis.from_url(REDIS_URL)
    bus = client.pubsub()
    bus.subscribe("room")
    assert bus.get_message(timeout=5)["type"] == "subscribe"
    client.publish("room", "hello")
    assert bus.get_message(timeout=5)["data"] == b"hello"
""",
}
DATABASE = {
    "app/main.py": """
import psycopg2
from fastapi import FastAPI

psycopg2.connect("postgresql://me@localhost:5432/x")
app = FastAPI()
""",
    "tests/test_app.py": "def test_it():\n    import app.main\n",
}


async def _finish(files, probe=None):
    state = _state(files)
    repair = AsyncMock(side_effect=AssertionError("paid for a repair"))
    return state, await ProjectFinisher(repair, Budget(), probe or DockerProjectProbe()).finish(
        state
    )


@pytest.mark.parametrize(
    ("code", "settings"),
    [
        ('import redis\nU = os.getenv("REDIS_URL")', {"REDIS_URL": "redis://localhost:6379/0"}),
        ('U = os.getenv("BROKER", "redis://cache/1")', {"BROKER": "redis://localhost:6379/1"}),
        ('import redis\nH = os.getenv("REDIS_HOST", "redis")', {"REDIS_HOST": "localhost"}),
        ('import redis\nP = os.getenv("REDIS_PORT", "6380")', {"REDIS_PORT": "6379"}),
        ('import redis\nU = os.getenv("REDIS_URL", "redis://localhost:6379/0")', {}),
        ('import redis\nP = os.getenv("REDIS_PASSWORD")', {}),
    ],
)
def test_the_project_is_told_where_redis_is(code, settings):
    assert service_settings({"app/config.py": code}) == {"redis": settings}


def test_what_only_tests_or_text_mention_is_not_needed():
    files = {
        "app/main.py": '"""Like redis://x."""\nU = os.getenv("DATABASE_URL", "sqlite:///a.db")',
        "tests/test_a.py": "import redis",
    }
    assert needed_services(files) == []
    files["app/db.py"] = 'U = os.getenv("EVENTS_URL", "postgresql+asyncpg://db/x")'
    assert [service.label for service in needed_services(files)] == ["PostgreSQL"]


def test_the_readme_says_how_to_start_redis(tmp_path):
    write_planned_project(tmp_path, _state(CHAT))
    readme = (tmp_path / "README.md").read_text()
    assert readme.index("docker run -d -p 127.0.0.1:6379:6379 redis:") < readme.index(
        "uvicorn app.main"
    )
    write_planned_project(tmp_path / "b", _state(DATABASE))
    assert "PostgreSQL must be running" in (tmp_path / "b" / "README.md").read_text()


@needs_docker
async def test_redis_runs_next_to_the_project():
    _, report = await _finish(CHAT)
    assert report.ok, report.lines()
    assert {"Starts: yes", "Tests: 1 passed"} <= {
        line.split(" in ")[0].replace("1 warning", "") for line in report.lines()
    }
    assert "Redis: ran during the check, and the project connected to it" in report.lines()


@needs_docker
async def test_a_project_that_hides_a_redis_error_is_not_called_tested():
    hidden = CHAT["app/main.py"].replace("    await client.ping()\n", "")
    _, report = await _finish(
        {**CHAT, "app/main.py": hidden, "tests/test_bus.py": "def test_x(): 0"}
    )
    assert report.ok and any("did not connect to it: not tested" in x for x in report.lines())


@needs_docker
async def test_a_server_that_cannot_be_there_is_no_fault_of_the_code():
    _, report = await _finish(DATABASE)
    assert report.ok, report.lines()
    assert "Starts: not tried" in report.lines()
    assert any(
        x.startswith("Tests: not tested, because they need PostgreSQL") for x in report.lines()
    )
    assert any(x.startswith("PostgreSQL: was not there") for x in report.lines())


@needs_docker
async def test_a_real_fault_next_to_redis_is_still_found():
    state = _state({**CHAT, "app/main.py": CHAT["app/main.py"] + "\nboom\n"})
    problems, probe = await ProjectFinisher(AsyncMock(), Budget(), DockerProjectProbe())._look(
        state
    )
    assert problems and "boom" in problems[0].message and probe is not None
