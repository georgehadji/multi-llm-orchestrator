"""Decomposed tasks keep their hard validators, and the code they run sees no secrets."""

import json
import subprocess
from types import SimpleNamespace

import pytest

from orchestrator.application.decomposer import Decomposer
from orchestrator.quality import validators

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("name", ["AUDIT_FAKE_API_KEY", "DATABASE_URL", "AUDIT_PLAIN_NAME"])
def test_generated_code_does_not_see_the_users_environment(monkeypatch, name):
    monkeypatch.setenv(name, "audit-fake-value")
    code = (
        "import os\n"
        "found = [k for k, v in os.environ.items() if v == 'audit-fake-value']\n"
        "assert not found, found\n"
    )

    result = validators.validate_pytest(code)

    assert result.passed, result.details
    assert "passed" in result.details


def test_generated_code_gets_a_temporary_home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / "marker").write_text("x")
    code = (
        "import pathlib, tempfile\n"
        "assert not (pathlib.Path.home() / 'marker').exists()\n"
        "tempfile.TemporaryFile().close()\n"
    )

    result = validators.validate_pytest(code)

    assert result.passed, result.details


def _item(task_type="code_generation", **kwargs):
    return {"id": "task_001", "type": task_type, "prompt": "write it", **kwargs}


def _parser():
    return Decomposer.__new__(Decomposer)  # parsing uses no collaborators


def _parse_whole(item):
    return _parser()._parse_decomposition(json.dumps([item]))["task_001"]


def _parse_cut_off(item):
    return _parser()._repair_partial_tasks([item])["task_001"]


@pytest.mark.parametrize("parse", [_parse_whole, _parse_cut_off])
@pytest.mark.parametrize(
    "item, kept",
    [
        (_item(hard_validators=["python_syntax", "pytest"]), ["python_syntax", "pytest"]),
        (_item(hard_validators="json_schema"), ["json_schema"]),
        (_item(hard_validators=["ruff", "anti_slop", "no_such", 3, ["x"], "ruff"]), ["ruff"]),
        (_item("code_review", hard_validators=["python_syntax", "json_schema"]), ["json_schema"]),
        (_item(hard_validators=None), []),
        (_item(hard_validators={"pytest": True}), []),
        (_item(), []),
    ],
)
def test_decomposed_tasks_keep_the_validators_the_prompt_offers(parse, item, kept):
    assert parse(item).hard_validators == kept


DOCUMENT = "\\documentclass{article}\\begin{document}Hi\\end{document}"


@pytest.mark.parametrize(
    "answer, log, passed",
    [
        (f"Here:\n```latex\n{DOCUMENT}\n```", None, True),
        (DOCUMENT, "! LaTeX Error: File `rare.sty' not found.", True),
        (DOCUMENT, "! Undefined control sequence.", False),
        ("\\section{Only a part}", "! LaTeX Error: Missing \\begin{document}.", True),
    ],
)
def test_latex_validator_rejects_only_broken_documents(monkeypatch, answer, log, passed):
    def run(argv, cwd, **_):
        assert "-no-shell-escape" in argv
        with open(argv[-1], encoding="utf-8") as tex:
            assert tex.read().strip() == DOCUMENT
        return subprocess.CompletedProcess(argv, 1 if log else 0, stdout=log or "", stderr="")

    monkeypatch.setattr(validators, "subprocess", SimpleNamespace(run=run, TimeoutExpired=OSError))

    result = validators.validate_latex(answer)

    assert result.passed == passed
    assert passed or log in result.details
