"""Regression tests for audit findings DA-06, DA-10, DA-11, DA-12 and DA-34."""

from __future__ import annotations

import importlib.util
import sys
import time

import pytest

from orchestrator.application.verification_gate import VerificationGate
from orchestrator.domain.verification import CheckOutcome, VerificationPolicy
from orchestrator.infrastructure import verification_checks as checks

pytestmark = pytest.mark.unit


# ── DA-10: generated code never runs directly on this computer ───────────────


async def test_build_check_does_not_run_code_without_docker(monkeypatch, tmp_path):
    def no_docker(**_kwargs):
        raise RuntimeError("no Docker")

    monkeypatch.setattr(checks, "resolve_sandbox", no_docker)
    trace = tmp_path / "ran"

    ok, reason = await checks._make_build_check().run(f"open({str(trace)!r}, 'w')\n")

    assert ok and reason.startswith("not checked")
    assert not trace.exists()


async def test_build_check_asks_for_docker_only(monkeypatch):
    asked = {}

    class Sandbox:
        async def exec(self, argv, **kwargs):
            asked.update(kwargs)
            return 1, "", "ValueError: no"

    monkeypatch.setattr(checks, "resolve_sandbox", lambda **kw: asked.update(kw) or Sandbox())

    assert await checks._make_build_check().run("x = 1\n") == (False, "ValueError: no")
    assert asked["tier"] == "docker" and "env" not in asked


@pytest.mark.parametrize("code", [-1, 125, 127])
async def test_build_check_does_not_blame_the_code_when_docker_fails(code):
    class Sandbox:
        async def exec(self, argv, **kwargs):
            return code, "", "docker: cannot pull the image"

    ok, reason = await checks._make_build_check(Sandbox()).run("x = 1\n")

    assert ok and reason.startswith("not checked")


# ── DA-06: only one Python module is judged as Python ────────────────────────

NOT_ONE_PYTHON_MODULE = {
    "markdown": "# A heading\n\nThe water comes from the well.",
    "prose": "Our class of 2020 will import goods.",
    "wrapped prose": "We changed this\nfor users in most places:\nimport duties fell",
    "named files": "**a.py**\n```python\nx = 1\n```\n\n**b.py**\n```python\ny = 2\n```",
    "files without names": "```python\n# a.py\nx = 1\n```\n\n```python\n# b.py\ny = 2\n```",
    "yaml": "on: push\njobs:\n  build:\n    steps:\n      - uses: x\n        with:\n          a: b",
    "dotenv": "API_URL=http://localhost\nAPI_NAME=",
    "typescript": "import React, { useState } from 'react'\nclass A extends B {\n}",
    "kotlin": "import kotlin.math.abs\n\nclass Point(val x: Int) {\n}",
    "ruby": "def add(a, b)\n  a + b\nend",
    "json": '{"a": 1}',
    "tagged shell": "```bash\nx = 1\n```",
    "html": "<html><pre>\nfrom mylib import Client\n</pre></html>",
    "typescript with a sample": "export const s = `\nfrom fastapi import FastAPI\n`;",
    "swift": "import Foundation\nlet x = 1\nprint(x)",
    "doctest": "```python\n>>> add(1, 2)\n3\n```",
    "console": "```pycon\n>>> add(1, 2)\n3\n```",
    "toml": '```pyproject.toml\n[project]\nname = "x"\n```',
}


@pytest.mark.parametrize("name", NOT_ONE_PYTHON_MODULE)
async def test_prose_markdown_and_multi_file_answers_are_not_one_python_module(name):
    text = NOT_ONE_PYTHON_MODULE[name]

    assert checks.is_python_code(text) is False
    assert await checks._make_syntax_check().run(text) == (True, "")


@pytest.mark.parametrize(
    "text",
    [
        "def f(:\n    pass",
        "import os\nx = = 1",
        "x = ",
        "for i in range(3)\n    print(i)",
        "```python\nthis was broken\n```",
        "def page(:\n    return '</div>'  # let it be\n",
        "import os, sys\nx = (1,\n",
        "app = FastAPI(\n    title='x',\n",
        "x = 'hello\n",
        "with open('a') as f:\n    data = json.load(f",
    ],
)
async def test_broken_python_still_fails_the_syntax_check(text):
    assert checks.is_python_code(text) is True
    ok, reason = await checks._make_syntax_check().run(text)
    assert not ok
    assert "SyntaxError" in reason


@pytest.mark.parametrize(
    "text",
    [
        "Here is the module:\n\n```python\ndef add(a, b)\n    return a + b\n```",
        "**a.py**\n```python\nx = 1\n```\n**b.py**\n```python\nDATA = dict(a=1,",
        '```python\n"""Use:\n```\nadd(1)\n```\n"""\ndef add(a, b)\n    return a\n```',
    ],
)
async def test_broken_python_block_in_a_document_fails_the_syntax_check(text):
    ok, reason = await checks._make_syntax_check().run(text)
    assert not ok
    assert "SyntaxError" in reason


@pytest.mark.parametrize(
    "text",
    [
        'The module:\n```python\n"""Use:\n```\nadd(1)\n```\n"""\nx = 1\n```\nDone.',
        "Run it:\n```\n$ pip install x\n```\nThen:\n```python\nawait main()\n```",
    ],
)
async def test_valid_document_passes_the_syntax_check(text):
    assert await checks._make_syntax_check().run(text) == (True, "")


@pytest.mark.parametrize("tail", ["\n" * 60_000, "  \n" * 30_000, "\n" * 60_000 + "x"])
def test_long_blank_runs_are_classified_quickly(tail):
    start = time.monotonic()
    assert not checks.is_python_code("Some prose here." + tail)
    assert time.monotonic() - start < 1


def test_valid_python_is_recognised_whatever_words_it_contains():
    assert checks.is_python_code('"""Set the type of </div>, ```let x``` be."""\nx = 1\n')


# ── DA-11: the policy names the checks that veto ─────────────────────────────


def _gate(policy: dict, **outcomes: bool) -> VerificationGate:
    def check(name: str, ok: bool):
        async def run(_artifact):
            return ok, "" if ok else "bad"

        return checks.make_check_adapter(name=name, run=run)

    return VerificationGate(
        [check(name, ok) for name, ok in outcomes.items()], policy=VerificationPolicy(checks=policy)
    )


async def test_recommended_check_does_not_veto():
    policy = {"lint": CheckOutcome.RECOMMENDED, "syntax": CheckOutcome.REQUIRED}

    result = await _gate(policy, lint=False, syntax=True).run("x = 1")

    assert result.passed
    assert result.score == 1.0
    assert result.failure_summary == {"lint": "bad"}  # still reported


@pytest.mark.parametrize("policy", [{"syntax": CheckOutcome.REQUIRED}, {}])
async def test_required_or_unlisted_check_still_vetoes(policy):
    result = await _gate(policy, syntax=False).run("x = 1")

    assert not result.passed
    assert result.score == VerificationGate.FAIL_SCORE_FLOOR


async def test_shadow_check_does_not_veto():
    gate = _gate({"test_execution": CheckOutcome.REQUIRED}, test_execution=False)

    assert (await gate.run("x = 1", non_blocking={"test_execution"})).passed


@pytest.mark.parametrize(("tool", "name"), [("ruff", "lint"), ("mypy", "type_check")])
def test_missing_optional_tool_does_not_fail_the_output(monkeypatch, tool, name):
    """A check whose tool is missing is left out, so it can neither pass nor fail."""
    real = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda n, *a: None if n == tool else real(n, *a)
    )

    assert name not in {c.name for c in checks.default_checks()}


# ── DA-12: the security check looks at calls, not at text ────────────────────


@pytest.mark.parametrize(
    "text",
    [
        "Never call eval() or exec() on user input.",
        "const m = regex.exec(line); console.log(m);",
        "def f(x: int) -> int:\n    return retrieval(x)\n",
        "def f():\n    '''Never use eval(x).'''\n",
        "```js\nregex.exec(line)\n```",
    ],
)
async def test_security_check_ignores_names_that_are_not_calls_to_them(text):
    assert await checks._make_security_check().run(text) == (True, "")


@pytest.mark.parametrize(
    "text",
    [
        "x = 'let it be'\neval(x)",
        "import yaml\nyaml.load(\n    data\n)",
        "import builtins\nbuiltins.exec(x)",
        '```python\n"""```"""\neval(x)\n```',
        "**a.py**\n```python\nx = 1\n```\n**b.py**\n```python\neval(y)\n```",
        "b.py:\n```\neval(y)\n```",
        "1. b.py\n   ```python3\n   eval(y)\n   ```",
        "b.py was cut off:\n```python\neval(y)",
        "- b.py\n\n- ```python\n  eval(y)\n  ```",
        "b.py:\n````python\neval(y)\n````",
        "b.py:\n~~~python\neval(y)\n~~~",
        "b.py:\n```text\neval(y)\n```",
        "Notebook:\n```python\n%matplotlib inline\neval(y)\n```",
        'The module:\n```python\n"""Use:\n```\nf()\n```\n"""\neval(y)\n```',
        "import pickle\nx = list(map(pickle.loads, blobs))",
        "import subprocess\npool.submit(subprocess.call, cmd, shell=True)",
        "__builtins__.eval(x)",
        "import _pickle\n_pickle.loads(x)",
        "import ruamel.yaml\nruamel.yaml.load(x)",
    ],
)
async def test_security_check_finds_risky_calls(text):
    ok, reason = await checks._make_security_check().run(text)

    assert not ok
    assert reason.startswith("L")


async def test_security_check_accepts_a_long_call_chain():
    assert await checks._make_security_check().run("x = q" + ".a(1)" * 400) == (True, "")


# ── DA-34: the time limit covers the whole run ───────────────────────────────


async def test_lsp_timeout_covers_the_whole_run(monkeypatch, tmp_path):
    """The checker is a wrapper that starts the real work in a child, as pyright does."""
    from orchestrator.infrastructure import lsp_validator as lsp

    target = tmp_path / "x.py"
    target.write_text("x = 1", encoding="utf-8")
    done = tmp_path / "child-finished"
    child = f"import time, pathlib; time.sleep(4); pathlib.Path({str(done)!r}).touch()"
    wrapper = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {child!r}])"
    slow = (sys.executable, lambda _p: [sys.executable, "-c", wrapper], lambda _out: [])
    monkeypatch.setitem(lsp._SERVERS, "python", slow)
    monkeypatch.setattr(lsp, "_binary_exists", lambda _name: True)

    start = time.monotonic()
    assert await lsp.LspValidator(timeout_seconds=1).validate_file(str(target)) == []
    assert time.monotonic() - start < 3.5

    time.sleep(max(0.0, 5.5 - (time.monotonic() - start)))
    assert not done.exists(), "the child outlived the time limit"


@pytest.mark.skipif(sys.platform == "win32", reason="needs POSIX process groups")
async def test_lsp_timeout_stops_a_child_whose_parent_has_exited(monkeypatch, tmp_path):
    from orchestrator.infrastructure import lsp_validator as lsp

    target = tmp_path / "x.py"
    target.write_text("x = 1", encoding="utf-8")
    done = tmp_path / "child-finished"
    child = f"import time, pathlib; time.sleep(3); pathlib.Path({str(done)!r}).touch()"
    wrapper = f"import subprocess, sys; subprocess.Popen([sys.executable, '-c', {child!r}])"
    orphan = (sys.executable, lambda _p: [sys.executable, "-c", wrapper], lambda _out: [])
    monkeypatch.setitem(lsp._SERVERS, "python", orphan)
    monkeypatch.setattr(lsp, "_binary_exists", lambda _name: True)

    assert await lsp.LspValidator(timeout_seconds=1).validate_file(str(target)) == []

    time.sleep(3.5)
    assert not done.exists(), "the child outlived the time limit"
