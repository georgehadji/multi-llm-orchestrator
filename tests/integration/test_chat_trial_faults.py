"""What the trial chat build showed: it worked, and its report said less than that."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.application.project_finisher import ProjectFinisher
from orchestrator.application.project_layout import share_layout
from orchestrator.application.project_runner import ProjectRunner
from orchestrator.application.project_settings import settings_of
from orchestrator.budget import Budget
from orchestrator.domain.ports import ProjectProbeResult
from orchestrator.engine_core.state_coordinator import StateCoordinator
from orchestrator.infrastructure.sandboxes.project_probe import _pytest_summary
from orchestrator.infrastructure.verification_checks import _make_build_check
from orchestrator.models import ProjectStatus, Task, TaskStatus, TaskType

from .test_third_trial_faults import _result, _state

pytestmark = pytest.mark.integration

FILES = {
    "app/main.py": "app = 1",
    "app/pubsub.py": "bus = 1",
    "tests/test_app.py": "def test_x():\n    assert True",
    "tests/load_test.py": 'def main(): ...\n\n\nif __name__ == "__main__":\n    main()',
}


def _reviewed(code_status=TaskStatus.COMPLETED):
    state = _state(FILES)
    state.tasks["r"] = Task(id="r", type=TaskType.CODE_REVIEW, prompt="Review")
    state.results["r"] = _result("r", "pubsub.py is missing")
    state.results["r"].status, state.results["r"].score = TaskStatus.DEGRADED, 0.65
    state.results["app/main.py"].status = code_status
    return state


@pytest.mark.parametrize(
    ("tests_ok", "code_status", "expected"),
    [
        (True, TaskStatus.COMPLETED, ProjectStatus.SUCCESS),
        (None, TaskStatus.COMPLETED, ProjectStatus.COMPLETED_DEGRADED),
        (True, TaskStatus.DEGRADED, ProjectStatus.COMPLETED_DEGRADED),
    ],
)
async def test_a_low_review_does_not_overrule_tests_that_passed(tests_ok, code_status, expected):
    state = _reviewed(code_status)
    probe = AsyncMock()
    probe.try_out.return_value = ProjectProbeResult(installed=True, started=True, tests_ok=tests_ok)
    callables = MagicMock(
        finish_project=ProjectFinisher(AsyncMock(), Budget(), probe).finish,
        determine_final_status=StateCoordinator().determine_final_status,
    )
    runner = SimpleNamespace(_callables=callables, _run_state=SimpleNamespace())
    await ProjectRunner._finish(runner, state)
    assert state.status == expected and "r" in state.results
    lines = runner._run_state.delivery.lines()
    assert any("Review r scored 0.65" in line for line in lines)
    assert [line for line in lines if "load_test" in line] == [
        "Not run: tests/load_test.py. Start it by hand."
    ]


def test_a_review_knows_every_file():
    tasks = {p: Task(id=p, type=TaskType.CODE_GEN, prompt="x", target_path=p) for p in FILES}
    tasks["r"] = Task(
        id="r", type=TaskType.CODE_REVIEW, prompt="Review", dependencies=["app/main.py"]
    )
    assert share_layout(tasks)
    assert set(tasks["r"].dependencies) == set(FILES)
    assert "- app/pubsub.py" in str(tasks["r"].context)


def test_the_test_count_is_found_before_a_warning():
    text = "...\n24 passed, 1 warning in 1.20s\n/x/plugin.py:207: PytestDeprecationWarning: unset"
    assert _pytest_summary(text) == "24 passed, 1 warning in 1.20s"
    assert _pytest_summary("usage error") == "usage error" and _pytest_summary("") == ""


@pytest.mark.parametrize(
    ("default", "shown"),
    [
        ("Field(default_factory=list)", "[]"),
        ("Field(default_factory=lambda: uuid4().hex)", "set in the code"),
        ("['a']", "['a']"),
        ("-1", "-1"),
    ],
)
def test_the_readme_shows_no_code_as_a_default(default, shown):
    (setting,) = settings_of(
        {"app/config.py": f"class S(BaseSettings):\n    x: object = {default}"}
    )
    assert setting.default == shown


@pytest.mark.parametrize(
    ("error", "passed"),
    [
        ("ImportError: this needs that the Python 'greenlet' library is installed", True),
        ("NameError: name 'x' is not defined", False),
    ],
)
async def test_a_library_that_another_one_misses_is_no_fault_of_the_code(error, passed):
    sandbox = MagicMock(exec=AsyncMock(return_value=(1, "", error)))
    assert (await _make_build_check(sandbox).run("```python\nimport a\n```"))[0] is passed
