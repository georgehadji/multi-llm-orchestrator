"""What the fourth trial build missed: its migration could not run, and it was not safe."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from orchestrator.application.project_finisher import ProjectFinisher
from orchestrator.application.project_layout import LAYOUT_RULES, project_files
from orchestrator.application.project_settings import settings_of, unsafe_settings
from orchestrator.budget import Budget
from orchestrator.crosscutting.jsonl import read_jsonl, upsert_jsonl
from orchestrator.domain.ports import ProjectProbeResult
from orchestrator.infrastructure.sandboxes.docker_sandbox import _docker_available
from orchestrator.infrastructure.sandboxes.project_probe import DockerProjectProbe
from orchestrator.models import Task

from .test_third_trial_faults import SERVICE, _result, _state

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("code", "said"),
    [
        ('class Settings(BaseSettings):\n    jwt_secret_key: str = "change-me"', "JWT_SECRET_KEY"),
        ('class S(BaseSettings):\n    k: str = Field("dev", alias="APP_SECRET")', "APP_SECRET"),
        ('SECRET_KEY = os.getenv("SECRET_KEY", "dev")', "SECRET_KEY"),
        ('SECRET_KEY = os.environ.get("K") or "dev"', "SECRET_KEY"),
        ('app.add_middleware(CORSMiddleware, allow_origins=["*"])', "allow_origins"),
        ('class S(BaseSettings):\n    cors_origins: list[str] = ["*"]', "CORS_ORIGINS"),
        ('class S(BaseSettings):\n    jwt_secret_key: str = ""', ""),
        ("SECRET_KEY = secrets.token_urlsafe(32)", ""),
        ('SECRET_KEY = os.environ["SECRET_KEY"]', ""),
        ('app.add_middleware(CORSMiddleware, allow_origins=settings.origins)\nX = "*"', ""),
    ],
)
def test_unsafe_settings_are_found(code, said):
    found = [str(problem) for problem in unsafe_settings({"app/config.py": code})]
    assert any(said in text for text in found) if said else not found


def test_the_settings_are_read_from_the_code():
    code = (
        "class Settings(BaseSettings):\n"
        '    model_config = SettingsConfigDict(env_prefix="APP_")\n'
        '    database_url: str = "sqlite:///./app.db"\n'
        "    secret: str\n"
        'DEBUG = os.getenv("DEBUG")'
    )
    found = {s.name: (s.default, s.secret) for s in settings_of({"app/config.py": code})}
    assert found == {
        "APP_DATABASE_URL": ("sqlite:///./app.db", False),
        "APP_SECRET": ("", True),
        "DEBUG": ("", False),
    }


def test_only_migrations_create_the_tables():
    app = {"app/main.py": "Base.metadata.create_all(bind=engine)", "tests/test_a.py": "create_all"}
    assert not unsafe_settings(app)
    (problem,) = unsafe_settings({**app, "migrations/versions/0001_first.py": "revision = '1'"})
    assert problem.path == "app/main.py" and "create_all" in problem.message
    assert "no other file calls `create_all`" in LAYOUT_RULES


async def test_an_unsafe_project_is_repaired_and_still_tried_out():
    state = _state({"app/main.py": 'SECRET_KEY = "dev"\napp = FastAPI()'})
    assert 'Never allow "*"' in str(state.tasks["app/main.py"].context)
    probe = AsyncMock()
    probe.try_out.return_value = ProjectProbeResult(installed=True, started=True)

    async def write(task: Task):
        assert "fixed default" in task.revision_context
        return _result(task.id, "SECRET_KEY = secrets.token_urlsafe(32)\napp = FastAPI()")

    report = await ProjectFinisher(write, Budget(), probe).finish(state)
    assert report.ok and probe.try_out.await_count == 2


async def test_a_forgotten_alembic_ini_is_written():
    files = {path: text for path, text in SERVICE.items() if path != "alembic.ini"}
    state = _state(files)
    asked = []

    async def write(task: Task):
        asked.append(task.target_path)
        return _result(task.id, SERVICE["alembic.ini"])

    report = await ProjectFinisher(write, Budget()).finish(state)
    assert report.ok, report.problems
    assert asked == ["alembic.ini"] and "script_location" in project_files(state)["alembic.ini"]


@pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")
@pytest.mark.parametrize(
    ("changed", "said"),
    [
        # The fault of the trial: the server's module made the tables before the migration.
        (
            {
                "app/models.py": "\n\nfrom app.database import engine\nBase.metadata.create_all(engine)\n"
            },
            "already exists",
        ),
        ({"app/models.py": "    nickname: Mapped[str]\n"}, "nickname"),
    ],
)
async def test_a_migration_that_does_not_fit_is_found_in_docker(changed, said):
    files = {path: text + changed.get(path, "") for path, text in SERVICE.items()}
    state = _state(files)
    finisher = ProjectFinisher(AsyncMock(), Budget(), DockerProjectProbe())
    problems, probe = await finisher._look(state)
    assert probe is not None and probe.migrated is False and probe.started is None
    assert any("migrations do not work" in str(p) and said in str(p) for p in problems)


def test_a_damaged_line_does_not_stop_the_others(tmp_path):
    path = tmp_path / "experiments.jsonl"
    path.write_text('{"id": "a", "n": 1}\n\x00\x00\x00\n{"id": "b", "n": 1}\n')
    upsert_jsonl(path, "id", {"id": "a", "n": 2})
    assert read_jsonl(path) == [{"id": "b", "n": 1}, {"id": "a", "n": 2}]
    assert [p.name for p in tmp_path.iterdir()] == ["experiments.jsonl"]
