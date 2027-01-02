"""What the third trial build got wrong: its plan was cut off, and it built the rest anyway.

The last test builds a whole project, from the plan to its tests in Docker. Only the
models are stand-ins.
"""

from __future__ import annotations

import json
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.analysis.assumption_gate import surface_assumptions
from orchestrator.application.decomposer import Decomposer
from orchestrator.application.decomposer_service import decompose_project
from orchestrator.application.plan_check import missing_parts, save_plan_answer
from orchestrator.application.project_finisher import ProjectFinisher
from orchestrator.application.project_layout import share_layout
from orchestrator.budget import Budget
from orchestrator.cache import DiskCache
from orchestrator.domain.exceptions import OrchestratorError
from orchestrator.domain.step_models import PLAN_MAX_TOKENS
from orchestrator.engine import Orchestrator
from orchestrator.entrypoints.cli_dispatch import _closing, _finish_planned
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.sandboxes.docker_sandbox import _docker_available
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import (
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskResult,
    TaskStatus,
    TaskType,
)
from orchestrator.output_writer import write_output_dir

pytestmark = pytest.mark.integration

REQUEST = "A FastAPI service with SQLite and Alembic migrations"
CRITERIA = "Unit tests cover the login"


def _plan(*paths: str, **dependencies: list[str]) -> str:
    """A plan with one task per file. The prompts hold braces, as real ones do."""
    return json.dumps(
        [
            {
                "id": f"T{n:02d}",
                "type": "code_generation",
                "prompt": f'Write {path}. Errors look like {{"error": {{"code": {{"n": 1}}}}}}.',
                "target_path": path,
                "dependencies": dependencies.get(f"T{n:02d}", []),
            }
            for n, path in enumerate(paths, 1)
        ]
    )


WHOLE = ("app/main.py", "migrations/versions/0001_first.py", "tests/test_login.py")


@pytest.fixture(autouse=True)
def _own_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("ORCH_CACHE_HOME", str(tmp_path / "cache"))


def _answer(text: str, finish_reason: str = "stop") -> APIResponse:
    raw = SimpleNamespace(choices=[SimpleNamespace(finish_reason=finish_reason)])
    return APIResponse(text=text, model=Model.GPT_4O_MINI, cost_usd=0.1, raw_response=raw)


async def _decompose(*answers: APIResponse):
    client = MagicMock(call=AsyncMock(side_effect=list(answers)), has_openrouter_key=False)
    selector = MagicMock(decomposition_model=lambda _p: Model.CLAUDE_OPUS_5_5)
    tasks = await decompose_project(
        project=REQUEST,
        criteria=CRITERIA,
        model=Model.CLAUDE_OPUS_5_5,
        client=client,
        decomposer=Decomposer(client=client, selector=selector),
        api_health={},
        record_failure_fn=AsyncMock(),
        charge_fn=AsyncMock(),
        project_context=MagicMock(tech_stack=["python"], is_empty=lambda: True),
    )
    return tasks, client


# ── The plan ──────────────────────────────────────────────────────────────────


async def test_a_plan_that_was_cut_off_is_not_used(tmp_path):
    cut = _plan(*WHOLE)[:-90]
    tasks, client = await _decompose(_answer(cut, "length"), _answer(_plan(*WHOLE)))
    assert [task.target_path for task in tasks.values()] == list(WHOLE)
    assert client.call.await_args.kwargs["max_tokens"] == PLAN_MAX_TOKENS
    saved = sorted((tmp_path / "cache" / "plans").glob("*.txt"))
    assert len(saved) == 2
    assert "finish_reason: length" in saved[0].read_text() and cut in saved[0].read_text()


def test_saved_answers_sort_by_time_when_the_second_changes(tmp_path, monkeypatch):
    """The second and its fraction came from two looks at the clock."""
    second = 1_800_000_000 * 10**9
    for text, moment in (("first", second - 1), ("second", second + 1)):
        monkeypatch.setattr("time.time_ns", lambda moment=moment: moment)
        save_plan_answer(text, "m")
    saved = sorted((tmp_path / "cache" / "plans").glob("*.txt"))
    assert [path.read_text().split()[-1] for path in saved] == ["first", "second"]


async def test_an_incomplete_plan_is_asked_for_again_with_the_reason():
    partial = _plan("app/main.py", T01=["T07"])
    tasks, client = await _decompose(_answer(partial), _answer(_plan(*WHOLE)))
    assert len(tasks) == 3
    asked = client.call.await_args.kwargs["prompt"]
    assert "T01 depends on T07" in asked and "tests" in asked and "first migration" in asked


async def test_nothing_is_built_from_a_plan_that_stays_incomplete():
    partial = _answer(_plan("app/main.py", T01=["T07"]))
    with pytest.raises(OrchestratorError, match="incomplete, so nothing was built.*T07"):
        await _decompose(partial, partial)


def test_salvage_keeps_tasks_whose_text_holds_braces():
    text = "Here is the plan: " + _plan(*WHOLE).replace("},", "}\n,,", 1)
    found = Decomposer(client=None, selector=None)._try_parse_partial_json_array(text)
    assert found is not None
    assert [item["id"] for item in found] == ["T01", "T02", "T03"]


@pytest.mark.parametrize(
    ("paths", "request_text", "count"),
    [
        (WHOLE, f"{REQUEST} {CRITERIA}", 0),
        (("app/main.py",), f"{REQUEST} {CRITERIA}", 2),
        (("app/main.py", "tests/conftest.py"), CRITERIA, 1),
        (("app/main.py",), "A FastAPI service without tests", 0),
        (("tool.py",), "A command that renames files", 0),
    ],
)
def test_what_the_project_asks_for_is_looked_up_in_the_plan(paths, request_text, count):
    assert len(missing_parts(paths, request_text)) == count


def _task(tid: str, path: str, **kwargs) -> Task:
    return Task(id=tid, type=TaskType.CODE_GEN, prompt=f"Write {path}", target_path=path, **kwargs)


def test_a_task_that_writes_no_file_is_left_out():
    tasks = {
        "a": _task("a", "app/config.py"),
        "b": _task("b", "", dependencies=["a"]),
        "c": _task("c", "app/main.py", dependencies=["b"]),
    }
    assert share_layout(tasks)
    assert list(tasks) == ["a", "c"] and tasks["c"].dependencies == ["a"]


async def test_assumptions_in_a_code_fence_are_read():
    found = {"has_ambiguity": True, "assumptions": ["One user"]}
    client = MagicMock(call=AsyncMock(return_value=_answer(f"```json\n{json.dumps(found)}\n```")))
    report = await surface_assumptions("Make something nice for my shop", client)
    assert report.has_ambiguity and report.assumptions == ["One user"]


# ── The repair ────────────────────────────────────────────────────────────────


def _result(tid: str, code: str) -> TaskResult:
    return TaskResult(
        tid, f"```python\n{code}\n```", 0.9, Model.GPT_4O_MINI, status=TaskStatus.COMPLETED
    )


def _state(files: dict[str, str]) -> ProjectState:
    tasks = {path: _task(path, path) for path in files}
    assert share_layout(tasks)
    return ProjectState(
        project_description="Items",
        success_criteria="works",
        budget=Budget(),
        tasks=tasks,
        results={path: _result(path, code) for path, code in files.items()},
        execution_order=list(files),
        status=ProjectStatus.SUCCESS,
    )


async def test_the_repair_writes_a_file_that_the_plan_forgot():
    state = _state(
        {
            "app/security.py": "from app.exceptions import AuthError",
            "app/main.py": "from app.exceptions import AuthError\nfrom app.routers import auth",
            "app/routers/__init__.py": "",
        }
    )
    state.results["app/routers/__init__.py"] = _result("app/routers/__init__.py", "# routers")
    asked = []

    async def write(task: Task) -> TaskResult:
        asked.append(task.target_path)
        return _result(task.id, "class AuthError(Exception): ...")

    report = await ProjectFinisher(write, Budget()).finish(state)
    assert report.ok, report.problems
    # Two files want app/exceptions.py. One wants the router, which waits for a second look.
    assert asked == ["app/exceptions.py", "app/routers/auth.py"]
    assert "AuthError" in state.tasks["added_app_exceptions"].prompt


async def test_the_report_names_what_the_project_still_lacks():
    state = _state({"app/main.py": "from fastapi import FastAPI\n\napp = FastAPI()"})
    state.project_description, state.success_criteria = REQUEST, CRITERIA
    report = await ProjectFinisher(AsyncMock(), Budget()).finish(state)
    assert not report.ok
    assert any("tests" in p for p in report.problems)
    assert any("first migration" in p for p in report.problems)


# ── From the plan to a tested service ─────────────────────────────────────────

SERVICE = {
    "alembic.ini": "[alembic]\nscript_location = migrations\n",
    "app/config.py": """
import logging
import secrets

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "sqlite:///./app.db"
    secret_key: str = ""


settings = Settings()
if not settings.secret_key:
    settings.secret_key = secrets.token_urlsafe(32)
    logging.getLogger(__name__).warning("SECRET_KEY is not set: tokens end with this process")
""",
    "app/database.py": """
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

engine = create_engine(settings.database_url, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    pass
""",
    "app/models.py": """
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(unique=True)
    password: Mapped[bytes]
""",
    "app/security.py": """
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from app.config import settings


def hash_password(password: str) -> bytes:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt())


def matches(password: str, hashed: bytes) -> bool:
    return bcrypt.checkpw(password.encode(), hashed)


def make_token(email: str) -> str:
    until = datetime.now(timezone.utc) + timedelta(minutes=15)
    return jwt.encode({"sub": email, "exp": until}, settings.secret_key, algorithm="HS256")
""",
    "app/routers/auth.py": """
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, EmailStr
from sqlalchemy import select

from app.database import SessionLocal
from app.models import User
from app.security import hash_password, make_token, matches

router = APIRouter(prefix="/auth")


class Credentials(BaseModel):
    email: EmailStr
    password: str


@router.post("/register", status_code=201)
def register(data: Credentials):
    with SessionLocal() as session:
        session.add(User(email=data.email, password=hash_password(data.password)))
        session.commit()
    return {"email": data.email}


@router.post("/login")
def login(data: Credentials):
    with SessionLocal() as session:
        user = session.scalar(select(User).where(User.email == data.email))
    if user is None or not matches(data.password, user.password):
        raise HTTPException(status_code=401, detail="Wrong email or password")
    return {"access_token": make_token(data.email)}
""",
    "app/main.py": """
from fastapi import FastAPI

from app.routers import auth

app = FastAPI()
app.include_router(auth.router)
""",
    "migrations/env.py": """
from alembic import context

from app import models
from app.database import engine

with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=models.Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
""",
    "migrations/versions/0001_first.py": """
import sqlalchemy as sa
from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("email", sa.String, unique=True, nullable=False),
        sa.Column("password", sa.LargeBinary, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("users")
""",
    "tests/test_login.py": """
import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app.database import Base, engine
from app.main import app


@pytest.fixture(scope="module")
def client():
    Base.metadata.create_all(engine)
    with TestClient(app) as running:
        yield running


def test_a_user_registers_and_logs_in(client):
    user = {"email": "a@example.com", "password": "secret"}
    assert client.post("/auth/register", json=user).status_code == 201
    assert client.post("/auth/login", json=user).json()["access_token"]
    assert client.post("/auth/login", json={**user, "password": "x"}).status_code == 401
    assert client.post("/auth/login", json={"email": "no"}).status_code == 422


def test_the_docs_are_there(client):
    assert client.get("/docs").status_code == 200


def test_the_migration_is_valid():
    config = Config()
    config.set_main_option("script_location", "migrations")
    command.history(config)
""",
}


@pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")
async def test_a_service_is_planned_written_installed_started_and_tested(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    monkeypatch.setattr(
        "orchestrator.application.decomposer_service._structured_plan", AsyncMock(return_value={})
    )
    orch = Orchestrator(
        budget=Budget(max_usd=5),
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
    )
    plan = _plan(*SERVICE)
    plans = [plan[:-200], plan]

    async def answer(*, messages, **_kwargs):
        prompt = "\n".join(message["content"] for message in messages)
        written = re.search(r"You write (\S+)\. Your answer", prompt)
        if "Break down the given project" in prompt:
            text = plans.pop(0)
        elif written and prompt.startswith("You are a senior software engineer"):
            text = f"```python\n{SERVICE[written.group(1)].strip()}\n```"
        else:
            text = '{"score": 0.95, "issues": []}'
        return APIResponse(text=text, model=Model.GPT_4O_MINI, cost_usd=0.01)

    orch.client._dispatch = answer
    async with _closing(orch):
        state = await orch.run_project(
            f"{REQUEST} in Python, with JWT login", CRITERIA, project_id="p"
        )
    report = orch.delivery
    assert report is not None and report.ok, report and report.lines()
    assert report.probe is not None
    assert (report.probe.installed, report.probe.migrated, report.probe.started) == (True,) * 3
    assert (report.probe.tests_ok, report.probe.tests_passed) == (True, 3)
    assert state.status == ProjectStatus.SUCCESS
    path = write_output_dir(state, str(tmp_path / "out"), project_id="p", delivery=report)
    await _finish_planned(path, report)
    assert "Starts: yes" in capsys.readouterr().out
    readme = (path / "README.md").read_text()
    assert readme.index("alembic upgrade head") < readme.index("uvicorn app.main:app")
    assert "| `SECRET_KEY` | " in readme and "**Set your own before going live.**" in readme
    assert "alembic upgrade head && exec uvicorn" in (path / "Dockerfile").read_text()
