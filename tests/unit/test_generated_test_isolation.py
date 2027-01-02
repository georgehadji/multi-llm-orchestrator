"""Decomposed tasks keep their hard validators, and the code they run sees no secrets."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from orchestrator.application.decomposer import Decomposer
from orchestrator.domain.ports import ProjectProbeResult
from orchestrator.domain.task_factory import OFFERED_VALIDATORS
from orchestrator.engine_core import container
from orchestrator.infrastructure.state import _task_from_dict, _task_to_dict
from orchestrator.models import Model, TaskType
from orchestrator.output_writer import _ext_for, _render_content
from orchestrator.quality import validators
from orchestrator.structured_outputs import TaskInput

pytestmark = pytest.mark.unit


class _Probe:
    """Runs the tests of this file, whose code is known, without Docker."""

    used = 0

    async def try_out(self, files, requirements, entry, test_requirements, services=None):
        _Probe.used += 1
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            for name, text in {**files, "pytest.ini": ""}.items():
                (Path(folder) / name).write_text(text, encoding="utf-8")
            done = subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "--tb=short"],
                cwd=folder,
                capture_output=True,
                text=True,
            )
        ok = done.returncode == 0
        return ProjectProbeResult(installed=True, tests_ok=ok, error="" if ok else done.stdout)


@pytest.fixture
def probe(monkeypatch):
    _Probe.used = 0
    monkeypatch.setattr(container, "build_project_probe", _Probe)


@pytest.mark.parametrize("trial", [None, ProjectProbeResult(installed=None, error="no network")])
def test_generated_code_is_not_run_when_docker_cannot_isolate_it(monkeypatch, trial):
    async def try_out(*_args):
        return trial

    monkeypatch.setattr(container, "build_project_probe", lambda: SimpleNamespace(try_out=try_out))
    monkeypatch.setattr(subprocess, "run", MagicMock(side_effect=AssertionError("ran it here")))
    monkeypatch.setattr(subprocess, "Popen", MagicMock(side_effect=AssertionError("ran it here")))

    result = validators.validate_pytest("x = 1 / 0")

    assert result.passed
    assert result.details.startswith("Not run")


def test_code_that_needs_other_libraries_is_not_run(probe):
    result = validators.validate_pytest("import fastapi\nx = 1 / 0")

    assert result.passed and not _Probe.used


async def test_pytest_validator_works_while_an_event_loop_runs(probe):
    [bad] = validators.run_validators("x = 1 / 0", ["pytest"])
    [good] = await validators.async_run_validators("x = 1", ["pytest"])

    assert (bad.passed, good.passed) == (False, True)


@pytest.mark.parametrize(
    "code",
    [
        "import os\nif not os.getenv('AUDIT_UNSET'):\n    raise RuntimeError('set it')",
        "import os\nPORT = int(os.getenv('AUDIT_UNSET'))",
        "from os import environ\nKEY = environ['AUDIT_UNSET']",
        "import argparse\np = argparse.ArgumentParser()\np.add_argument('x')\np.parse_args([])",
        "import sys\nsys.exit(0)",
        "DATA = open('config.json').read()",
        "from queue import TaskQueue",
        "from .models import User",
        "import xml.not_a_real_module",
    ],
)
def test_scripts_and_project_files_are_not_rejected_for_running_alone(probe, code):
    assert validators.validate_pytest(code).passed


@pytest.mark.parametrize(
    "code",
    ["class NotFound(Exception): pass", "def f(a, b): return type(a) == type(b)", "a = 1; b = 2"],
)
def test_ruff_does_not_reject_compact_code(code):
    assert validators.validate_ruff(code).passed


def _item(task_type="code_generation", **kwargs):
    return {"id": "task_001", "type": task_type, "prompt": "write it", **kwargs}


def _parser():
    return Decomposer.__new__(Decomposer)  # parsing uses no collaborators


def _parse_whole(item):
    return _parser()._parse_decomposition(json.dumps([item]))["task_001"]


def _parse_cut_off(item):
    return _parser()._repair_partial_tasks([item])["task_001"]


def _parse_structured(item):
    return TaskInput(**item).to_task()


@pytest.mark.parametrize("parse", [_parse_whole, _parse_cut_off, _parse_structured])
@pytest.mark.parametrize(
    "item, kept",
    [
        (_item(hard_validators=["json_schema", "python_syntax"]), ["python_syntax", "json_schema"]),
        (_item(hard_validators=["ruff", "pytest", "no_such", "json_schema"]), ["json_schema"]),
        (_item("code_review", hard_validators=["python_syntax", "json_schema"]), ["json_schema"]),
        (_item(hard_validators=[]), []),
        (_item(), []),
    ],
)
def test_decomposed_tasks_keep_the_validators_they_were_offered(parse, item, kept):
    assert parse(item).hard_validators == kept


@pytest.mark.parametrize("parse", [_parse_whole, _parse_cut_off])
@pytest.mark.parametrize("value", [None, {"json_schema": True}, 3, [3, ["json_schema"]]])
def test_malformed_validators_are_ignored(parse, value):
    assert parse(_item(hard_validators=value)).hard_validators == []


@pytest.mark.parametrize("parse", [_parse_whole, _parse_cut_off])
def test_null_path_and_language_become_empty(parse):
    task = parse(_item(target_path=None, target_language=None))

    assert (task.target_path, task.target_language) == ("", "")


def test_structured_decomposition_survives_malformed_fields():
    for value in (None, "python_syntax", 3, [None, {}]):
        language = None if value == "python_syntax" else value
        item = TaskInput(**_item(hard_validators=value, target_language=language))
        assert item.to_task().hard_validators == []
        assert item.target_language == ""


def test_target_language_survives_a_resume():
    task = _parse_whole(_item(target_language="python"))

    assert _task_from_dict(_task_to_dict(task)).target_language == "python"


@pytest.mark.parametrize(
    "answer",
    [
        'Here it is:\n```json\n{"a": 1}\n```',
        '```json\n{"a": "```"}\n```',
        '```json\n{"a": 1}\n```\nRun it with `x`.',
        '/** Author: Someone */\n{"a": 1}',
        '```json\n/** Author: Someone */\n{"a": 1}\n```',
    ],
)
def test_json_that_is_written_correctly_is_accepted(answer):
    assert validators.validate_json_schema(answer).passed


@pytest.mark.parametrize(
    "answer",
    [
        'Example:\n```json\n{"a": 1}\n```\nAnswer:\n```json\n{"b": [1,',
        '```json\n{"a": 1}\n```\n```json\n{"b": [1,',
        '```json\n{"a": 1}\n```\n```json\n{"b": 2}\n```',
    ],
)
def test_json_answer_with_a_second_block_is_rejected(answer):
    assert not validators.validate_json_schema(answer).passed


@pytest.mark.parametrize(
    "answer", ['Here:\n```json\n{"a": 1}\n```', '/** Author: Someone */\n{"a": 1}']
)
def test_json_that_the_validator_accepts_is_written_as_json(answer):
    assert _ext_for(TaskType.DATA_EXTRACT, answer) == ".json"
    assert json.loads(_render_content(TaskType.DATA_EXTRACT, answer, ".json")) == {"a": 1}


def test_missing_setting_is_not_a_code_error(probe):
    assert validators.validate_pytest("import os\nX = os.getenv('NO_SUCH_KEY').strip()").passed


def test_json_validator_does_not_judge_a_python_file():
    task = _parse_whole(_item(target_path="src/export.py", hard_validators=["json_schema"]))

    assert validators.filter_validators_for_task(task, "x = 1") == []


@pytest.mark.parametrize(
    "code",
    [
        "import os\nKEY = os.getenv('K', 'd')\nprint(undefined_name)",
        "x = 1  # not from environ\nx.missing",
    ],
)
def test_reading_settings_does_not_excuse_broken_code(probe, code):
    assert not validators.validate_pytest(code).passed


async def test_both_decomposition_paths_ask_for_the_validators():
    systems = []

    async def call(*_, system="", **__):
        systems.append(system)
        raise RuntimeError("stop here")

    decomposer = Decomposer(client=SimpleNamespace(call=call), selector=MagicMock())
    decomposer._get_decomposition_models = lambda *_: [Model.GPT_4O_MINI]
    await decomposer.decompose("a tool", "works", api_health={})

    for text in (systems[0], json.dumps(TaskInput.model_json_schema())):
        assert "hard_validators" in text
        assert all(name in text for name in OFFERED_VALIDATORS)


DOCUMENT = "\\documentclass{article}\\begin{document}Hi\\end{document}"


@pytest.mark.parametrize(
    "answer, log, passed",
    [
        (f"Here:\n```latex\n{DOCUMENT}\n```", None, True),
        (DOCUMENT, "! LaTeX Error: File `rare.sty' not found.", True),
        (DOCUMENT, "! Undefined control sequence.", False),
        (f"/** Author: Someone */\n{DOCUMENT}", None, True),
        (f"Built on `\\documentclass{{x}}`.\n```latex\n{DOCUMENT}\n```", None, True),
        (f"```\n{DOCUMENT}\n```", None, True),
        (
            DOCUMENT,
            "! Fatal Package fontspec Error: The fontspec package requires either XeTeX",
            True,
        ),
        ("\\section{Only a part}", "! LaTeX Error: Missing \\begin{document}.", True),
    ],
)
def test_latex_validator_rejects_only_broken_documents(monkeypatch, answer, log, passed):
    def run(argv, cwd, **_):
        assert "-no-shell-escape" in argv
        with open(argv[-1], encoding="utf-8") as tex:
            assert tex.read().startswith(DOCUMENT)
        return subprocess.CompletedProcess(argv, 1 if log else 0, stdout=log or "", stderr="")

    monkeypatch.setattr(validators, "subprocess", SimpleNamespace(run=run, TimeoutExpired=OSError))

    result = validators.validate_latex(answer)

    assert result.passed == passed
    assert passed or log in result.details
