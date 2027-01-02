"""Julia as a target language: checks, saved files, language detection and prompts."""

from __future__ import annotations

import shutil

import pytest

from orchestrator.application.critique_cycle import CritiqueCycle
from orchestrator.application.project_runner import _detect_primary_language
from orchestrator.assembler import assemble_project
from orchestrator.domain.task_factory import TaskFactory
from orchestrator.engine_core.stages.critique import CritiqueStage
from orchestrator.infrastructure.verification_checks import is_python_code
from orchestrator.models import Budget, ProjectState, TaskResult, TaskStatus, TaskType
from orchestrator.output_writer import _ext_for, _render_content, extract_named_files
from orchestrator.prompt_builder import SystemPrompt
from orchestrator.quality.preflight import PreflightValidator
from orchestrator.quality.validators import (
    filter_validators_for_task,
    hard_validator_failures,
    validate_julia_syntax,
)

pytestmark = pytest.mark.unit
needs_julia = pytest.mark.skipif(shutil.which("julia") is None, reason="Julia is not installed")

GOOD = '''using LinearAlgebra, Printf

"""
    kick(p, q, K)

```jldoctest
julia> kick(0.0, 0.0, 1.0)
```
"""
function kick(p::Float64, q::Float64, K::Float64)
    pn = mod2pi(p + K * sin(q))
    return pn, mod2pi(q + pn)
end

println("lyapunov: ", 0.9)
'''
BROKEN = GOOD.replace("mod2pi(q + pn)\nend", "mod2pi(q + pn")


def _task(**changes):
    fields = {"target_path": "main.jl", "target_language": "julia", **changes}
    return TaskFactory.create("task_001", TaskType.CODE_GEN, "Write the program", **fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"target_language": ""},
        {"target_path": ""},
        {"target_path": "", "target_language": "Julia"},
        {"hard_validators": ["python_syntax", "ruff", "pytest", "length"]},
    ],
)
def test_a_julia_task_gets_the_julia_check_and_no_python_check(fields):
    names = filter_validators_for_task(_task(**fields), GOOD)
    assert "julia_syntax" in names
    assert not {"python_syntax", "ruff", "pytest"} & set(names)


def test_other_tasks_do_not_get_the_julia_check():
    python = _task(target_path="main.py", target_language="python")
    assert "julia_syntax" not in filter_validators_for_task(python, "x = 1")
    review = TaskFactory.create("r", TaskType.CODE_REVIEW, "Review it", target_language="julia")
    assert "julia_syntax" not in filter_validators_for_task(review, "The code is fine.")


@needs_julia
@pytest.mark.parametrize("wrap", ["{}", "```julia\n{}```", "Here it is:\n\n```jl\n{}```\n"])
async def test_broken_julia_fails_and_good_julia_passes(wrap):
    task = _task()
    assert await hard_validator_failures(task, wrap.format(GOOD)) == []
    failures = await hard_validator_failures(task, wrap.format(BROKEN))
    assert len(failures) == 1
    assert "line" in failures[0]


@needs_julia
def test_empty_julia_fails():
    assert not validate_julia_syntax("").passed


def test_without_julia_the_check_is_skipped_like_ruff(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    result = validate_julia_syntax(BROKEN)
    assert result.passed
    assert "not available" in result.details


@pytest.mark.parametrize(
    "source",
    [
        "import Random\nusing Printf\nf(x) = x^2\n",
        "import Random\nstruct P\n  x::Int\nend\n",
        'include("map.jl")\nprintln("x: ", advance(1.0, 2.0))\n',
    ],
)
def test_julia_is_not_taken_for_broken_python(source):
    assert not is_python_code(source)


@pytest.mark.parametrize("output", [GOOD, f"```julia\n{GOOD}```"])
def test_julia_is_saved_as_jl(output):
    assert _ext_for(TaskType.CODE_GEN, output, "julia") == ".jl"
    assert _render_content(TaskType.CODE_GEN, output, ".jl").strip() == GOOD.strip()


def test_named_julia_files_are_extracted():
    files = extract_named_files(
        f"**main.jl**\n```julia\n{GOOD.replace('```', '')}```\n\n"
        "**map.jl**\n```julia\nadvance(x::Float64, k::Float64) = mod2pi(x + k * sin(x))\n```\n"
    )
    assert set(files) == {"main.jl", "map.jl"}


def test_a_julia_project_is_assembled_unchanged(tmp_path):
    state = ProjectState(project_description="d", success_criteria="c", budget=Budget(max_usd=1.0))
    task = _task()
    state.tasks = {task.id: task}
    state.execution_order = [task.id]
    state.results = {
        task.id: TaskResult(
            task_id=task.id,
            output=f"```julia\n{GOOD}```",
            score=0.9,
            model_used=None,
            status=TaskStatus.COMPLETED,
        )
    }
    assemble_project(state, tmp_path)
    assert (tmp_path / "main.jl").read_text(encoding="utf-8").strip() == GOOD.strip()


@pytest.mark.parametrize(
    ("description", "language"),
    [
        ("Write a Julia program for the standard map with a grid layout", "julia"),
        ("Simulate asteroids in Julia behind a REST API", "julia"),
        ("Plot the Julia set in Python", "python"),
        ("An HTML page that draws the Julia set", "html"),
        ("Draw Julia sets with a responsive layout", "css"),
        ("A REST API for Julia Smith's bakery", "python"),
    ],
)
def test_julia_projects_are_recognised(description, language):
    assert _detect_primary_language(description) == language


def test_the_system_prompt_asks_for_julia_and_not_for_python():
    prompt = SystemPrompt.build("code_gen", target_language="julia")
    assert "Julia" in prompt
    for python_only in ("mypy", "pytest", "SOLID"):
        assert python_only not in prompt


def test_language_servers_are_not_given_julia_as_python():
    assert CritiqueStage._detect_language(_task()) == "julia"
    assert CritiqueCycle._detect_language(None, _task()) == "julia"


def test_bare_julia_counts_as_code_before_delivery():
    bare = "function f(x::Int)\n    return x^2\nend\n"
    check = PreflightValidator()._check_format
    assert check(bare, {"task_type": "code_generation"}).passed
    assert not check("I could not do it.", {"task_type": "code_generation"}).passed
