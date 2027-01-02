"""A project of many files: planned as one, checked, repaired, installed and started."""

from __future__ import annotations

import json
import re
import subprocess
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from orchestrator.application.decomposer_service import decompose_project
from orchestrator.application.project_finisher import DeliveryReport, ProjectFinisher
from orchestrator.application.project_layout import (
    check_files,
    is_planned,
    project_files,
    requirements,
    share_layout,
    web_entry,
)
from orchestrator.application.testing.tests_first import TestsFirstService
from orchestrator.budget import Budget
from orchestrator.cache import DiskCache
from orchestrator.domain.ports import ProjectProbeResult
from orchestrator.domain.pypi_names import requirements_for
from orchestrator.engine import Orchestrator
from orchestrator.entrypoints.cli_dispatch import _closing, _finish_planned
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.sandboxes import DockerProjectProbe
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
from orchestrator.project_mgmt.assembler import ModuleInfo, ProjectAssembler
from orchestrator.structured_outputs import TaskInput

pytestmark = pytest.mark.integration

API = {
    "app/database.py": """
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

engine = create_engine("sqlite:///./app.db", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine)


class Base(DeclarativeBase):
    pass
""",
    "app/models.py": """
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


class Item(Base):
    __tablename__ = "items"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str]
""",
    "app/main.py": """
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.database import Base, SessionLocal, engine
from app.models import Item


@asynccontextmanager
async def lifespan(app):
    Base.metadata.create_all(engine)
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/items", status_code=201)
def create(name: str):
    with SessionLocal() as session:
        item = Item(name=name)
        session.add(item)
        session.commit()
        return {"id": item.id}
""",
    "tests/test_items.py": """
from fastapi.testclient import TestClient

from app.main import app


def test_an_item_is_stored():
    with TestClient(app) as client:
        assert client.post("/items", params={"name": "a"}).json() == {"id": 1}
""",
}


def _result(tid: str, code: str, cost: float = 0.01) -> TaskResult:
    return TaskResult(
        task_id=tid,
        output=f"```python\n{code.strip()}\n```",
        score=0.9,
        model_used=Model.GPT_4O_MINI,
        cost_usd=cost,
        status=TaskStatus.COMPLETED,
    )


def _state(files: dict[str, str]) -> ProjectState:
    tasks = {
        f"task_{n:03d}": Task(
            id=f"task_{n:03d}", type=TaskType.CODE_GEN, prompt=f"Write {path}", target_path=path
        )
        for n, path in enumerate(files, 1)
    }
    assert share_layout(tasks)
    return ProjectState(
        project_description="Items API\nwith a database",
        success_criteria="works",
        budget=Budget(),
        tasks=tasks,
        results={
            tid: _result(tid, code) for tid, code in zip(tasks, files.values(), strict=True) if code
        },
        execution_order=list(tasks),
        status=ProjectStatus.SUCCESS,
    )


def _problems(files: dict[str, str]) -> list[str]:
    state = _state(files)
    return [str(p) for p in check_files(project_files(state), state.tasks)]


# ── The plan ──────────────────────────────────────────────────────────────────


def test_every_task_is_told_about_all_files_and_the_entry_comes_last():
    tasks = _state({"tests/test_items.py": "x", "app/main.py": "x", "app/models.py": "x"}).tasks
    test, main, models = tasks.values()
    assert "app/main.py" in models.context and "You write app/models.py" in models.context
    assert main.dependencies == [models.id]
    assert test.dependencies == [main.id]
    assert is_planned(tasks)


def test_two_tasks_for_one_file_follow_each_other():
    tasks = {
        tid: Task(id=tid, type=TaskType.CODE_GEN, prompt="Write it", target_path="app/models.py")
        for tid in ("a", "b")
    }
    share_layout(tasks)
    assert tasks["b"].dependencies == ["a"]
    assert "exists already" in tasks["b"].prompt


@pytest.mark.parametrize("path", ["", "../secrets.py", "/etc/x.py", "C:/x.py"])
def test_a_path_outside_the_project_is_no_plan(path):
    task = Task(id="a", type=TaskType.CODE_GEN, prompt="Write it", target_path=path)
    assert not share_layout({"a": task})
    assert task.target_path == ""


def test_the_decomposition_can_name_the_file():
    task = TaskInput(
        id="task_001",
        type="code_generation",
        prompt="Write the models",
        target_path="app/models.py",
    ).to_task()
    assert task.target_path == "app/models.py"


@pytest.mark.parametrize(
    ("stack", "profile", "planned"),
    [
        (["python", "fastapi"], None, True),
        (["typescript"], None, False),
        (["python"], "web", False),
    ],
)
async def test_the_planner_is_asked_for_files_of_a_python_project(stack, profile, planned):
    decomposer = SimpleNamespace(decompose=AsyncMock(return_value={}))
    await decompose_project(
        project="Items API",
        criteria="works",
        model=Model.GPT_4O_MINI,
        client=SimpleNamespace(has_openrouter_key=False),
        decomposer=decomposer,
        api_health={},
        record_failure_fn=AsyncMock(),
        charge_fn=AsyncMock(),
        app_profile=profile,
        project_context=SimpleNamespace(tech_stack=stack),
    )
    assert ("target_path" in decomposer.decompose.call_args.kwargs["project"]) is planned


def test_a_planned_file_is_not_tested_alone(monkeypatch):
    config = SimpleNamespace(enable_tdd_first=True)
    monkeypatch.setattr(
        "orchestrator.application.testing.tests_first.get_optimization_config", lambda: config
    )
    service = TestsFirstService(None, Budget(), None, None)
    alone = Task(id="a", type=TaskType.CODE_GEN, prompt="Write it", target_path="app/models.py")
    assert service.applies_to(alone)
    assert not service.applies_to(_state(API).tasks["task_002"])


# ── The checks ────────────────────────────────────────────────────────────────


def test_files_that_fit_together_have_no_problem():
    assert _problems(API) == []


@pytest.mark.parametrize(
    ("path", "code", "message"),
    [
        ("app/models.py", "from app.db import Base", "app.db, which is no file"),
        ("app/models.py", "from database import Base", "database, which is no file"),
        ("app/models.py", "from .database import Engine", "Engine from app.database"),
        ("app/models.py", "def broken(:", "syntax error"),
        ("app/models.py", "", "was not written"),
    ],
)
def test_what_does_not_fit_is_found(path, code, message):
    found = _problems({**API, path: code})
    assert any(problem.startswith(path) and message in problem for problem in found), found


def test_a_server_that_nobody_creates_is_found():
    files = {"app/main.py": "from fastapi import APIRouter\n\nrouter = APIRouter()"}
    assert any("no file creates the server" in problem for problem in _problems(files))


def test_requirements_are_package_names_and_leave_out_the_projects_own_files():
    run, dev = requirements(project_files(_state(API)))
    assert [r.split(">")[0] for r in run] == ["fastapi", "sqlalchemy", "uvicorn[standard]"]
    assert [r.split(">")[0] for r in dev] == ["httpx", "pytest"]
    other = {"a.py": "import yaml\nfrom jose import jwt\nimport os\nimport something_rare"}
    names = [r.split(">")[0] for r in requirements_for(other, [])]
    assert set(names) == {"pyyaml", "python-jose[cryptography]", "something_rare"}


def test_a_project_without_a_plan_gets_real_package_names_too(tmp_path):
    assembler = ProjectAssembler(tmp_path, _state(API))
    for name, code in {"auth": "from jose import jwt\nimport models", "models": "x = 1"}.items():
        assembler.modules.append(ModuleInfo(name=name, content=code, task_id=name))
    names = {need.split(">")[0] for need in assembler._extract_dependencies()}
    assert names == {"pydantic-settings", "python-jose[cryptography]"}


# ── The repair ────────────────────────────────────────────────────────────────


class _Writer:
    """Stands in for the engine's execute_task."""

    def __init__(self, code: str) -> None:
        self.code, self.tasks = code, []

    async def __call__(self, task: Task) -> TaskResult:
        self.tasks.append(task)
        return _result(task.id, self.code, cost=0.02)


class _Probe:
    def __init__(self, *results: ProjectProbeResult | None) -> None:
        self.results = list(results)

    async def try_out(self, *_args) -> ProjectProbeResult | None:
        return self.results.pop(0) if len(self.results) > 1 else self.results[0]


async def test_a_broken_file_is_written_again_by_its_author():
    state = _state({**API, "app/models.py": "from app.db import Base"})
    writer = _Writer(API["app/models.py"])
    report = await ProjectFinisher(writer, Budget()).finish(state)
    assert report.ok
    assert [task.target_path for task in writer.tasks] == ["app/models.py"]
    assert "app.db" in writer.tasks[0].revision_context
    assert "app/database.py: Base" in writer.tasks[0].revision_context
    assert state.results["task_002"].cost_usd == pytest.approx(0.03)


async def test_what_cannot_be_repaired_is_reported():
    state = _state({**API, "app/models.py": "from app.database import Nothing\nItem = 1"})
    writer = _Writer("from app.database import Nothing\nItem = None")
    report = await ProjectFinisher(writer, Budget()).finish(state)
    assert not report.ok and "Nothing from app.database" in report.problems[0]
    # The same problem came back, so the second and third rounds are not paid for.
    assert [task.target_path for task in writer.tasks] == ["app/models.py"]


async def test_a_repair_that_makes_it_worse_is_dropped():
    state = _state({**API, "app/models.py": "from app.db import Base\nclass Item: ..."})
    before = state.results["task_002"].output
    report = await ProjectFinisher(
        _Writer("from app.database import A\nfrom app.models import B"), Budget()
    ).finish(state)
    assert not report.ok
    assert state.results["task_002"].output == before


async def test_no_repair_without_budget():
    state = _state({**API, "app/models.py": "from app.db import Base"})
    writer = _Writer(API["app/models.py"])
    report = await ProjectFinisher(writer, Budget(max_usd=1.0, spent_usd=1.0)).finish(state)
    assert not report.ok and writer.tasks == []


async def test_a_server_that_does_not_start_is_repaired_where_the_error_is():
    crash = 'File "/tmp/project/app/main.py", line 3\n  File "/tmp/project/app/models.py", line 9'
    probe = _Probe(
        ProjectProbeResult(installed=True, started=False, error=crash),
        ProjectProbeResult(installed=True, started=True, tests_ok=True, tests_summary="1 passed"),
    )
    writer = _Writer(API["app/models.py"])
    report = await ProjectFinisher(writer, Budget(), probe).finish(_state(API))
    assert report.ok and report.entry == "app.main:app"
    assert [task.target_path for task in writer.tasks] == ["app/models.py"]
    assert "Starts: yes" in report.lines()


async def test_without_docker_the_report_says_that_nothing_was_tried():
    report = await ProjectFinisher(_Writer(""), Budget(), _Probe(None)).finish(_state(API))
    assert report.ok
    assert "needs Docker" in report.lines()[0]


async def test_a_lost_connection_is_not_the_projects_fault():
    probe = _Probe(ProjectProbeResult(error="ERROR: no connection"))
    writer = _Writer("")
    report = await ProjectFinisher(writer, Budget(), probe).finish(_state(API))
    assert report.ok and writer.tasks == []
    assert "no connection" in report.lines()[0]


# ── The files on disk ─────────────────────────────────────────────────────────


def test_the_project_is_written_where_it_was_planned(tmp_path):
    report = DeliveryReport(problems=["tests fail"], entry="app.main:app")
    write_output_dir(_state(API), str(tmp_path), project_id="p", delivery=report)
    for path, code in API.items():
        assert (tmp_path / path).read_text().strip() == code.strip()
    assert (tmp_path / "app/__init__.py").exists()
    assert "fastapi" in (tmp_path / "requirements.txt").read_text()
    assert '"app.main:app"' in (tmp_path / "Dockerfile").read_text()
    readme = (tmp_path / "README.md").read_text()
    assert readme.startswith("# Items API\n") and "uvicorn app.main:app" in readme
    assert "Problem: tests fail" in readme
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["delivery"]["ok"] is False
    assert "app/models.py" in json.dumps(summary["tasks"])
    assert not list(tmp_path.glob("task_*"))


# ── In Docker ─────────────────────────────────────────────────────────────────


def _docker_works() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


needs_docker = pytest.mark.skipif(not _docker_works(), reason="needs a running Docker")


async def _try(files: dict[str, str]) -> ProjectProbeResult:
    made = project_files(_state(files))
    run, dev = requirements(made)
    result = await DockerProjectProbe().try_out(made, run, web_entry(made), dev)
    assert result is not None
    return result


@needs_docker
async def test_docker_installs_starts_and_tests_a_project():
    result = await _try(API)
    assert (result.installed, result.started, result.tests_ok) == (True, True, True), result
    assert result.tests_passed == 1


@needs_docker
async def test_docker_finds_a_server_that_does_not_start():
    result = await _try({**API, "app/models.py": API["app/models.py"] + "\nraise ValueError('no')"})
    assert result.started is False
    assert "app/models.py" in result.error and "ValueError: no" in result.error


@needs_docker
async def test_docker_finds_a_package_that_does_not_exist():
    code = "import surely_not_a_package_abc123\n" + API["app/models.py"]
    result = await _try({**API, "app/models.py": code})
    assert result.installed is False
    assert "surely_not_a_package_abc123" in result.error.replace("-", "_")


# ── The whole run ─────────────────────────────────────────────────────────────


# How the calls that write a file begin. The others review, score or check claims.
_WRITER_PROMPTS = ("You are a senior software engineer", "You are an expert executing")


@pytest.mark.parametrize("fixable", [True, False])
async def test_a_run_repairs_its_project_or_says_that_it_does_not_work(
    tmp_path, monkeypatch, fixable
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")
    monkeypatch.setenv("ORCH_SANDBOX_TIER", "docker")
    monkeypatch.setattr(DockerProjectProbe, "try_out", AsyncMock(return_value=None))
    orch = Orchestrator(
        budget=Budget(),
        cache=DiskCache(tmp_path / "c.db"),
        state_manager=StateManager(tmp_path / "s.db"),
    )
    asked = []

    async def answer(*, messages, **_kwargs):
        prompt = "\n".join(message["content"] for message in messages)
        written = re.search(r"You write (\S+\.py)\.", prompt)
        text = '{"score": 0.95, "issues": []}'
        if written and prompt.startswith(_WRITER_PROMPTS):
            path = written.group(1)
            asked.append(path)
            code = API[path]
            if path == "app/models.py" and not (fixable and "app.db" in prompt):
                code = code.replace("app.database", "app.db")
            text = f"```python\n{code}\n```"
        return APIResponse(text=text, model=Model.GPT_4O_MINI, cost_usd=0.01)

    orch.client._dispatch = answer
    tasks = {
        f"t{n}": Task(id=f"t{n}", type=TaskType.CODE_GEN, prompt=f"Write {p}", target_path=p)
        for n, p in enumerate(API)
    }
    orch._project_runner._generator = SimpleNamespace(
        decompose=AsyncMock(return_value=SimpleNamespace(succeeded=True, tasks=tasks, error=None))
    )
    async with _closing(orch):
        state = await orch.run_project("Items API", "works", project_id="p")

    assert asked.index("app/main.py") > asked.index("app/models.py")
    assert orch.delivery.ok is fixable, orch.delivery.problems
    expected = ProjectStatus.SUCCESS if fixable else ProjectStatus.COMPLETED_DEGRADED
    assert state.status == expected
    path = write_output_dir(state, str(tmp_path / "out"), project_id="p", delivery=orch.delivery)
    assert ("app.database" in (path / "app/models.py").read_text()) is fixable
    if fixable:
        await _finish_planned(path, orch.delivery)
    else:
        with pytest.raises(SystemExit):
            await _finish_planned(path, orch.delivery)
    assert (path / "app/main.py").exists() and (path / "tests/test_items.py").exists()
