"""Generated apps and sites work: regression tests for plan PR 9.

Covers audit findings DA-17, DA-18, DA-19, DA-20, DA-23, DA-24, DA-40 and DA-41.
Every external program is replaced, except the Python interpreter that imports a
generated package and the one that runs a generated test.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from orchestrator.app_assembler import AppAssembler
from orchestrator.app_builder import AppBuilder
from orchestrator.app_verifier import AppVerifier, VerifyReport
from orchestrator.domain.ports import AppTrial, CommandOutcome, ProjectProbeResult
from orchestrator.budget import Budget
from orchestrator.engine_core.dep_resolver import DependencyResolver
from orchestrator.models import (
    Model,
    ProjectState,
    ProjectStatus,
    Task,
    TaskResult,
    TaskStatus,
    TaskType,
)
from orchestrator.output_organizer import OutputOrganizer
from orchestrator.output_writer import _ext_for, _extract_code_for_py_task, _render_content
from orchestrator.project_mgmt.assembler import ProjectAssembler
from orchestrator.scaffold import _TEMPLATE_MAP
from orchestrator.web_assembler import WebProjectAssembler

pytestmark = pytest.mark.integration


def _task(task_id: str = "t", target_path: str = "", language: str = "") -> Task:
    task = Task(id=task_id, type=TaskType.CODE_GEN, prompt="p", target_language=language)
    task.target_path = target_path
    return task


def _result(output: str, task_id: str = "t", status: TaskStatus = TaskStatus.COMPLETED):
    return TaskResult(
        task_id=task_id, output=output, score=0.9, model_used=next(iter(Model)), status=status
    )


def _state(*pairs: tuple[Task, str], description: str = "A <web> project") -> ProjectState:
    return ProjectState(
        project_description=description,
        success_criteria="it works",
        budget=Budget(max_usd=1.0),
        tasks={task.id: task for task, _ in pairs},
        results={task.id: _result(output, task.id) for task, output in pairs},
        status=ProjectStatus.SUCCESS if pairs else ProjectStatus.SYSTEM_FAILURE,
        execution_order=[task.id for task, _ in pairs],
    )


# ── DA-17: dependencies with extras ──────────────────────────────────────────


@pytest.mark.parametrize(
    "listed",
    [
        '"uvicorn[standard]>=0.27",',
        "'uvicorn[standard]>=0.27',",
        "# don't remove [this]\n    \"uvicorn[standard]>=0.27\",  # it's needed",
    ],
)
def test_pyproject_with_extras_stays_valid_toml(tmp_path, listed):
    tomllib = pytest.importorskip("tomllib")
    pyproject = tmp_path / "pyproject.toml"
    pyproject.write_text(
        f'[project]\nname = "a"\ndependencies = [\n    {listed}\n]\n'
        '[tool.x]\ndev-dependencies = ["keep"]\n',
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text("import uvicorn\n", encoding="utf-8")

    for _ in range(2):  # the second run meets the extras that the first one wrote
        DependencyResolver().resolve(tmp_path)

    data = tomllib.loads(pyproject.read_text(encoding="utf-8"))
    assert data["project"]["dependencies"] == ["uvicorn[standard]>=0.27.0"]
    assert data["tool"]["x"]["dev-dependencies"] == ["keep"]


@pytest.mark.parametrize(
    "text",
    [
        '[project]\nname = "a"\n  dependencies = ["old"]\n',
        '[tool.hatch.envs.test]\ndependencies = ["keep"]\n\n[project]\nname = "a"\n'
        'dependencies = ["old"]\n',
        '[project]\nname = "a"\ndependencies = [\n  "t[x]; extra == \\"d]\\"",\n]\n',
    ],
    ids=["indented", "other-section-first", "escaped-quotes"],
)
def test_only_the_dependencies_of_the_project_are_replaced(tmp_path, text):
    tomllib = pytest.importorskip("tomllib")
    (tmp_path / "pyproject.toml").write_text(text, encoding="utf-8")
    (tmp_path / "main.py").write_text("import httpx\n", encoding="utf-8")

    DependencyResolver().resolve(tmp_path)

    data = tomllib.loads((tmp_path / "pyproject.toml").read_text(encoding="utf-8"))
    (dependency,) = data["project"]["dependencies"]
    assert dependency.startswith("httpx")
    if "tool" in data:
        assert data["tool"]["hatch"]["envs"]["test"]["dependencies"] == ["keep"]


def _trial(*codes: int) -> AppTrial:
    return AppTrial(True, outcomes=[CommandOutcome(code) for code in codes])


def _verify(folder: Path, app_type: str, trial: AppTrial | None) -> VerifyReport:
    async def run_commands(*_args):
        return trial

    profile = SimpleNamespace(app_type=app_type, test_command="pytest", run_command="app")
    return AppVerifier(SimpleNamespace(run_commands=run_commands)).verify_local(folder, profile)


def test_server_that_the_code_does_not_import_is_a_requirement(tmp_path):
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "api.py").write_text("X = 1\n", encoding="utf-8")
    (tmp_path / "main.py").write_text(
        "from fastapi import FastAPI\nfrom app.api import X\napp = FastAPI()\n", encoding="utf-8"
    )

    DependencyResolver().resolve(tmp_path)

    written = (tmp_path / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert [re.split(r"[\[>=]", line)[0] for line in written] == ["fastapi", "uvicorn"]


@pytest.mark.parametrize("app_type", sorted(_TEMPLATE_MAP))
def test_json_files_of_a_scaffold_are_valid(app_type):
    for name, text in _TEMPLATE_MAP[app_type].items():
        if name.endswith(".json"):
            json.loads(text)


# ── DA-18: start-up check by app type ────────────────────────────────────────


@pytest.mark.parametrize(
    ("app_type", "code", "ok"),
    [
        ("cli", 0, True),
        ("script", 0, True),
        ("generic", 0, True),
        ("cli", 1, False),
        ("fastapi", 0, False),
        ("flask", 0, False),
        ("fastapi", 124, True),
        ("script", 124, True),
        ("react-ts", 0, True),
        ("react-ts", 1, False),
    ],
)
def test_only_a_server_must_still_be_running(tmp_path, app_type, code, ok):
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")

    report = _verify(tmp_path, app_type, _trial(0, code))

    assert report.startup_ok is ok
    assert report.success is ok
    assert bool(report.errors) is not ok


@pytest.mark.parametrize(
    ("message", "ok"), [("usage: cli.py [-h] {add}\n", True), ("Traceback: boom\n", False)]
)
def test_cli_that_asks_for_an_argument_starts(tmp_path, message, ok):
    trial = AppTrial(True, outcomes=[CommandOutcome(0), CommandOutcome(2, message)])

    assert _verify(tmp_path, "cli", trial).startup_ok is ok


@pytest.mark.parametrize("has_page", [True, False])
def test_static_site_needs_only_its_page(tmp_path, has_page):
    if has_page:
        (tmp_path / "index.html").write_text("<p>hi</p>", encoding="utf-8")

    assert _verify(tmp_path, "static", None).success is has_page


# ── Generated code runs in Docker only ───────────────────────────────────────


@pytest.mark.parametrize("app_type", ["fastapi", "cli", "react-ts"])
def test_app_is_never_run_on_this_computer(tmp_path, monkeypatch, app_type):
    (tmp_path / "package.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(subprocess, "run", MagicMock(side_effect=AssertionError("ran it here")))
    monkeypatch.setattr(subprocess, "Popen", MagicMock(side_effect=AssertionError("ran it here")))

    DependencyResolver().resolve(tmp_path)
    report = _verify(tmp_path, app_type, None)

    assert "Docker" in report.not_checked
    assert not report.success and not report.errors


@pytest.mark.parametrize(
    ("trial", "not_checked", "error"),
    [
        (AppTrial(False, "No matching distribution"), "", "No matching distribution"),
        (AppTrial(None, "connection lost"), "connection lost", ""),
        (
            AppTrial(True, outcomes=[CommandOutcome(0), CommandOutcome(1, "", True)]),
            "needs the network",
            "",
        ),
    ],
    ids=["bad-library", "no-connection", "offline-build"],
)
def test_only_the_apps_own_faults_are_errors(tmp_path, trial, not_checked, error):
    report = _verify(tmp_path, "fastapi", trial)

    assert not report.success
    assert not_checked in report.not_checked and bool(report.not_checked) is bool(not_checked)
    assert error in "".join(report.errors) and bool(report.errors) is bool(error)


@pytest.mark.parametrize("errors", [[], ["Tests failed"]])
async def test_build_that_was_not_checked_is_kept_but_not_called_checked(
    tmp_path, monkeypatch, errors
):
    builder = AppBuilder()
    state = _state((_task(target_path="main.py"), "x = 1"))
    monkeypatch.setattr(builder, "_run_orchestrator", AsyncMock(return_value=state))
    report = VerifyReport(not_checked="Docker is not running", errors=errors)
    monkeypatch.setattr(builder._verifier, "verify_local", lambda *_a: report)

    result = await builder.build("d", "c", tmp_path, app_type_override="script")

    assert result.success is not bool(errors), result.errors
    assert result.local_verify.not_checked


def test_image_run_has_no_network_and_a_server_counts_as_started(tmp_path, monkeypatch):
    calls: list[list[str]] = []

    def run(cmd, **_k):
        calls.append(cmd)
        if cmd[1] == "run":
            raise subprocess.TimeoutExpired(cmd, 1)
        return MagicMock(returncode=0)

    monkeypatch.setattr(subprocess, "run", run)
    profile = SimpleNamespace(app_type="fastapi", run_command="uvicorn main:app")

    assert AppVerifier().verify_docker(tmp_path, profile).success
    started = next(c for c in calls if c[1] == "run")
    assert "--network=none" in started
    assert calls[-1] == ["docker", "rm", "--force", started[started.index("--name") + 1]]


def _docker_works() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _docker_works(), reason="needs a running Docker")
@pytest.mark.parametrize(
    ("app_type", "main", "ok"),
    [
        ("script", "print('done')", True),
        ("script", "input('name? ')", True),
        ("generic", "raise SystemExit(3)", False),
        ("fastapi", "import time; time.sleep(60)", True),
        ("fastapi", "print('not a server')", False),
    ],
    ids=["ends", "waits-for-input", "fails", "server", "no-server"],
)
def test_app_starts_in_docker(tmp_path, app_type, main, ok):
    (tmp_path / "main.py").write_text(main, encoding="utf-8")
    (tmp_path / "test_ok.py").write_text("def test_ok():\n    open('made', 'w')\n", "utf-8")
    profile = SimpleNamespace(
        app_type=app_type, test_command="pytest", run_command="python main.py"
    )

    report = AppVerifier().verify_local(tmp_path, profile)

    assert report.local_install_ok and report.tests_passed, report
    assert report.startup_ok is ok, report
    assert not (tmp_path / "made").exists()


@pytest.mark.skipif(not _docker_works(), reason="needs a running Docker")
def test_javascript_app_is_built_in_docker(tmp_path):
    scripts = {
        "preinstall": "touch /app/install-script-ran",
        "test": "test ! -e /app/install-script-ran && node -e \"require('ms')\" --",
        "build": "echo built > out.txt",
    }
    package = {"name": "a", "version": "1.0.0", "scripts": scripts, "dependencies": {"ms": "2"}}
    (tmp_path / "package.json").write_text(json.dumps(package), encoding="utf-8")
    profile = SimpleNamespace(app_type="react-ts", test_command="npm test", run_command="")

    report = AppVerifier().verify_local(tmp_path, profile)

    assert report.success, report
    assert [p.name for p in tmp_path.iterdir()] == ["package.json"]


# ── DA-20: a build that produced nothing ─────────────────────────────────────


@pytest.mark.parametrize(
    "state",
    [
        _state(),
        _state((_task(target_path="main.py"), "")),
        _state((_task(target_path=""), "x = 1")),
    ],
    ids=["no-results", "empty-output", "no-target-path"],
)
async def test_build_without_results_is_not_a_success(tmp_path, monkeypatch, state):
    builder = AppBuilder()
    monkeypatch.setattr(builder, "_run_orchestrator", AsyncMock(return_value=state))
    monkeypatch.setattr(builder._verifier, "verify_local", lambda *_a: VerifyReport(True, True))

    result = await builder.build("d", "c", tmp_path, app_type_override="script")

    assert result.success is False
    assert any("no file" in error for error in result.errors)


@pytest.mark.parametrize("failed_run", [True, False])
async def test_build_with_a_missing_part_is_not_a_success(tmp_path, monkeypatch, failed_run):
    state = _state(
        (_task("a", target_path="README.md"), "# App"),
        (_task("b", target_path="" if failed_run else "main.py"), ""),
    )
    if failed_run:
        state.status = ProjectStatus.SYSTEM_FAILURE
    builder = AppBuilder()
    monkeypatch.setattr(builder, "_run_orchestrator", AsyncMock(return_value=state))
    monkeypatch.setattr(builder._verifier, "verify_local", lambda *_a: VerifyReport(True, True))

    result = await builder.build("d", "c", tmp_path, app_type_override="script")

    assert result.success is False
    assert result.errors


async def test_build_with_a_written_file_is_a_success(tmp_path, monkeypatch):
    builder = AppBuilder()
    state = _state((_task(target_path="main.py"), "x = 1"))
    monkeypatch.setattr(builder, "_run_orchestrator", AsyncMock(return_value=state))
    monkeypatch.setattr(builder._verifier, "verify_local", lambda *_a: VerifyReport(True, True))

    result = await builder.build("d", "c", tmp_path, app_type_override="script")

    assert result.success is True, result.errors


# ── DA-23: web projects ──────────────────────────────────────────────────────

_PAGE = (
    "<!DOCTYPE html><html><head><style>p{color:red}</style></head>"
    "<body><p>hi</p><script>go()</script></body></html>"
)


def _site(tmp_path: Path, *pairs: tuple[Task, str]) -> Path:
    WebProjectAssembler().assemble(tmp_path, _state(*pairs))
    return tmp_path / "app"


def test_web_project_links_its_css_and_js_and_has_a_valid_manifest(tmp_path):
    app = _site(tmp_path, (_task(language="html"), _PAGE))

    html = (app / "index.html").read_text(encoding="utf-8")
    assert html.count('href="style.css"') == 1
    assert html.count('src="script.js"') == 1
    assert (app / "style.css").read_text(encoding="utf-8") == "p{color:red}"
    assert (app / "script.js").read_text(encoding="utf-8") == "go()"
    manifest = json.loads((app / "site.webmanifest").read_text(encoding="utf-8"))
    assert manifest["name"] == "A <web> project"


def test_web_project_does_not_link_twice_or_link_a_missing_file(tmp_path):
    page = '<html><head><link rel="stylesheet" href="./style.css"></head><body></body></html>'

    app = _site(tmp_path, (_task("a", language="html"), page), (_task("b"), "```css\np{}\n```"))

    html = (app / "index.html").read_text(encoding="utf-8")
    assert html.count("style.css") == 1
    assert "script.js" not in html
    assert not (app / "script.js").exists()


def test_web_project_links_when_the_page_uses_another_path(tmp_path):
    page = '<html><head><link rel="stylesheet" href="css/style.css"></head><body></body></html>'

    app = _site(tmp_path, (_task("a", language="html"), page), (_task("b"), "```css\np{}\n```"))

    assert 'href="style.css"' in (app / "index.html").read_text(encoding="utf-8")


def test_web_project_keeps_data_blocks_out_of_the_script(tmp_path):
    data = '<script type="application/ld+json">{"@type": "Person"}</script>'
    page = f"<html><head>{data}</head><body><script>go()</script></body></html>"

    app = _site(tmp_path, (_task(language="html"), page))

    assert (app / "script.js").read_text(encoding="utf-8") == "go()"
    assert data in (app / "index.html").read_text(encoding="utf-8")


def test_web_project_loads_module_code_as_a_module(tmp_path):
    page = (
        '<html><head></head><body><script type="module">'
        "import { go } from './go.js';\ngo();</script></body></html>"
    )

    app = _site(tmp_path, (_task(language="html"), page))

    html = (app / "index.html").read_text(encoding="utf-8")
    assert '<script type="module" src="script.js"' in html


def test_web_project_does_not_take_a_call_for_a_module(tmp_path):
    page = "<html><body><script>\nexportTasks();\nimportData(f);\n</script></body></html>"

    app = _site(tmp_path, (_task(language="html"), page))

    assert "module" not in (app / "index.html").read_text(encoding="utf-8")


def test_web_project_keeps_the_css_and_js_that_came_with_the_page(tmp_path):
    page = (
        '<html><head><link rel="stylesheet" href="style.css"></head>'
        '<body><p>hi</p><script src="script.js"></script></body></html>'
    )
    answer = f"```html\n{page}\n```\n```css\np{{}}\n```\n```js\ngo();\n```"

    app = _site(tmp_path, (_task(), answer))

    assert (app / "style.css").read_text(encoding="utf-8") == "p{}"
    assert (app / "script.js").read_text(encoding="utf-8") == "go();"


def test_web_project_links_inside_a_page_without_head_and_body(tmp_path):
    page = "<!DOCTYPE html>\n<title>T</title>\n<style>p{}</style><p>hi</p><script>go()</script>"

    html = (_site(tmp_path, (_task(language="html"), page)) / "index.html").read_text("utf-8")

    assert html.startswith("<!DOCTYPE html>\n<title>T</title>")
    assert html.index("style.css") < html.index("<p>hi</p>") < html.index("script.js")


def test_web_project_does_not_link_inside_a_comment(tmp_path):
    page = (
        "<html><head><!-- </head> --><style>p{}</style></head>"
        "<body><script>go()</script><!-- </body> --></body></html>"
    )

    html = (_site(tmp_path, (_task(language="html"), page)) / "index.html").read_text("utf-8")

    assert html.index("-->") < html.index("style.css") < html.index("<body>")
    assert html.index("<!-- </body> -->") < html.index("script.js")


def test_web_project_keeps_the_media_of_a_style_block(tmp_path):
    page = '<html><head><style media="print">nav{display:none}</style></head><body></body></html>'

    app = _site(tmp_path, (_task(language="html"), page))

    css = (app / "style.css").read_text(encoding="utf-8")
    assert css.split() == ["@media", "print", "{", "nav{display:none}", "}"]


@pytest.mark.parametrize("src", ["script.js", "./script.js", "/script.js"])
def test_web_project_defers_the_script_that_the_page_links(tmp_path, src):
    page = (
        f'<html><head><script src="{src}"></script></head>'
        "<body><p id=a></p><script>a.textContent = 1</script></body></html>"
    )

    html = (_site(tmp_path, (_task(language="html"), page)) / "index.html").read_text("utf-8")

    assert html.count("script.js") == 1
    assert '<script src="script.js" defer></script>' in html


def test_web_project_takes_inline_code_only_from_the_page_it_writes(tmp_path):
    draft = "<html><body><script>const app = 1;</script></body></html>"
    final = "<html><body><main>longer</main><script>const app = 2;</script></body></html>"

    app = _site(
        tmp_path, (_task("a", language="html"), draft), (_task("b", language="html"), final)
    )

    # Two "const app" in one file is a syntax error that stops the whole script.
    assert (app / "script.js").read_text(encoding="utf-8") == "const app = 2;"


def test_web_project_drops_the_prose_around_the_code(tmp_path):
    app = _site(
        tmp_path,
        (_task("a"), f"Here is the page:\n\n```html\n{_PAGE}\n```\nEnjoy!"),
        (_task("b"), "Here is the code:\n\n```js\nrun();\n```\nRun it:\n```bash\nnpx serve\n```"),
    )

    html = (app / "index.html").read_text(encoding="utf-8")
    script = (app / "script.js").read_text(encoding="utf-8")
    assert "Here is" not in html + script
    assert "```" not in html + script
    assert "run();" in script
    assert "npx" not in script


# ── DA-24: the generated Python package ──────────────────────────────────────


@pytest.mark.parametrize("with_pydantic", [True, False])
def test_generated_package_can_be_imported(tmp_path, with_pydantic):
    if with_pydantic:
        pytest.importorskip("pydantic_settings")
    code = (
        'def greet(name: str) -> str:\n    """Return a greeting."""\n    return f"Hello {name}"\n'
    )
    assembler = ProjectAssembler(tmp_path, _state((_task(), code), description="demo tool"))
    # Not assemble(): that also probes Docker and CI tools for 20 seconds.
    assembler._generate_directory_structure()
    assembler._generate_config_layer()
    block = "" if with_pydantic else "sys.modules['pydantic_settings'] = None; "

    done = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import sys; {block}import {assembler.project_name} as p; "
            "print(p.__version__, p.get_settings().app_version)",
        ],
        cwd=tmp_path / "src",
        capture_output=True,
        text=True,
        timeout=60,
    )

    assert done.returncode == 0, done.stderr
    assert done.stdout.split() == ["0.1.0", "0.1.0"]


def test_generated_package_survives_any_description(tmp_path):
    description = 'Tool for C:\\users\\new """paths"""\\'
    assembler = ProjectAssembler(tmp_path, _state((_task(), "x = 1"), description=description))
    assembler._generate_directory_structure()
    assembler._generate_config_layer()

    (source,) = (tmp_path / "src").glob("*/__init__.py")
    docstring = ast.get_docstring(ast.parse(source.read_text(encoding="utf-8")))
    assert docstring is not None
    assert description in docstring


# ── DA-40: code extraction ───────────────────────────────────────────────────


def test_first_code_block_wins():
    text = "```typescript\nconst a = 1;\n```\n\nInstall:\n```bash\nnpm i\n```"

    assert _extract_code_for_py_task(text).strip() == "const a = 1;"


def test_block_in_the_language_of_the_file_wins():
    text = "```js\nconst a = 1;\n```\n\nServe it:\n```python\nimport http.server\n```"

    assert _render_content(TaskType.CODE_GEN, text, ".js", "a.js").strip() == "const a = 1;"


def test_unfenced_code_of_another_language_is_kept_whole():
    code = "const a = 1;\nclass Foo {}\n"

    assert _render_content(TaskType.CODE_GEN, code, ".js", "a.js").strip() == code.strip()


@pytest.mark.parametrize("tag", ["python", "py", "python3", ""])
def test_python_block_is_found_under_any_of_its_names(tag):
    assert _extract_code_for_py_task(f"Here:\n```{tag}\nx = 1\n```\nDone.").strip() == "x = 1"


def test_unfenced_python_with_a_fenced_example_is_kept_whole():
    code = '"""Tool.\n\n```python\nrun()\n```\n"""\n\n\ndef run():\n    return 1\n'

    assert _extract_code_for_py_task(code).strip() == code.strip()


_SHELL = "#!/bin/sh\ncat > README.md <<EOF\n```bash\nnpm start\n```\nEOF\nnpm install"
_README = "My app.\n\n```bash\nnpm start\n```\n\nEnjoy."


@pytest.mark.parametrize(
    "text",
    [
        "Install first:\n```pip install flask```\n\nThen:\n```python\nimport os\n```",
        "1. ```bash\n   pip install x\n   ```\n2. The module:\n```python\nimport os\n```",
        "Here is the file: ```python\nimport os\n```",
        "```bash\npip install x\n```\n\n```\nimport os\n```",
        "Here:\r\n```python\r\nimport os\r\n```\r\nDone.",
    ],
    ids=["one-line-fence", "numbered-list", "fence-after-prose", "untagged-after-shell", "crlf"],
)
def test_python_is_found_between_other_fences(text):
    assert _extract_code_for_py_task(text).strip() == "import os"


def test_fenced_python_with_a_fenced_example_is_kept_whole():
    code = '"""Tool.\n\n```bash\nrun\n```\n"""\n\nx = 1'

    assert _extract_code_for_py_task(f"Here:\n```python\n{code}\n```\nDone.").strip() == code


def test_raw_task_file_is_named_after_its_main_code():
    script = '"""Tool.\n\n```bash\npip install x\n```\n"""\nx = 1\n'
    steps = "1. ```bash\n   pip install x\n   ```\n2. The module:\n```python\nx = 1\n```"

    assert _ext_for(TaskType.CODE_GEN, script) == ".py"
    assert _ext_for(TaskType.CODE_GEN, steps) == ".py"
    assert _ext_for(TaskType.CODE_GEN, "```bash\nls\n```") == ".sh"


@pytest.mark.parametrize(
    ("path", "output", "written"),
    [
        ("m.py", "```python\nx = 1\n```", "x = 1"),
        ("index.html", "```html\n<p>hi</p>\n```", "<p>hi</p>"),
        ("Dockerfile", "```dockerfile\nFROM python:3.12\n```", "FROM python:3.12"),
        ("requirements.txt", "```\nhttpx\n```", "httpx"),
        ("a.ts", "First:\n```bash\nnpm i\n```\nThen:\n```ts\nlet a = 1;\n```", "let a = 1;"),
        ("a.tsx", "```bash\nnpm i\n```\n```typescript\nlet a = 1;\n```", "let a = 1;"),
        ("tsconfig.json", "```json\n{\n  // strict\n}\n```", "{\n  // strict\n}"),
        ("README.md", "# App\n\n```bash\nnpm i\n```", "# App\n\n```bash\nnpm i\n```"),
        ("package.json", "```bash\nnpm i\n```\n```json\n{}\n```", "{}"),
        ("a.rs", "```bash\ncargo add serde\n```\n```rust\nfn a() {}\n```", "fn a() {}"),
        ("a.go", "```bash\ngo get x\n```\n```go\npackage a\n```", "package a"),
        ("A.java", "```xml\n<dependency/>\n```\n```java\nclass A {}\n```", "class A {}"),
        ("a.mjs", "```bash\nnpm i\n```\n```js\nrun()\n```", "run()"),
        ("A.vue", "```bash\nnpm i\n```\n```vue\n<template/>\n```", "<template/>"),
        ("Dockerfile", "```bash\ndocker build .\n```\n```dockerfile\nFROM a\n```", "FROM a"),
        ("run.sh", "```python\nx = 1\n```\n```shell\nls\n```", "ls"),
        ("run.sh", _SHELL, _SHELL),
        ("run.sh", f"```bash\n{_SHELL}\n```", _SHELL),
        ("a.js", "const md = `\n```bash\nrun\n```\n`;", "const md = `\n```bash\nrun\n```\n`;"),
        (
            "a.yaml",
            "title: x\ndescription: |\n  ```\n  a: 1\n  ```\nb: 2",
            "title: x\ndescription: |\n  ```\n  a: 1\n  ```\nb: 2",
        ),
        ("a.js", "a.js:\n```js\nrun()\n```", "run()"),
        ("a.js", "Here:\n```js\nrun()", "run()"),
        ("a.js", "here is the file\nyou asked for:\n```js\nrun()\n```", "run()"),
        ("a.js", "<think>\nplan\n</think>\n```js\nrun()\n```", "run()"),
        ("README", _README, _README),
        ("docs/guide.mdx", _README, _README),
        ("Makefile", "serve:\n\topen http://localhost", "serve:\n\topen http://localhost"),
    ],
)
def test_app_assembler_strips_the_code_fence(tmp_path, path, output, written):
    AppAssembler().assemble({"t": _result(output)}, {"t": _task(target_path=path)}, {}, tmp_path)

    assert (tmp_path / path).read_text(encoding="utf-8").strip() == written


# ── DA-41: the organizer's folder ────────────────────────────────────────────


async def test_organizer_uses_an_absolute_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    test_file = tmp_path / "out" / "tests" / "test_a.py"
    test_file.parent.mkdir(parents=True)
    test_file.write_text("def test_a():\n    assert True\n", encoding="utf-8")

    organizer = OutputOrganizer(Path("out"))
    assert organizer.output_dir == tmp_path.resolve() / "out"


class _Probe:
    """Stands in for Docker: says which tests failed."""

    def __init__(self, result):
        self.result, self.files = result, None

    async def try_out(self, files, requirements, entry, test_requirements, services=None):
        self.files = files
        return self.result


async def _organize(tmp_path, probe):
    (tmp_path / "tests").mkdir()
    for name in ("a", "b"):
        (tmp_path / "tests" / f"test_{name}.py").write_text(
            f"open({str(tmp_path / 'ran')!r}, 'w')\n\n\ndef test_x():\n    assert True\n"
        )
    organizer = OutputOrganizer(tmp_path, auto_generate_tests=False, fix_tests=False, probe=probe)
    report = await organizer.organize_project()
    assert not (tmp_path / "ran").exists(), "generated code ran on this computer"
    return report


@pytest.mark.parametrize("probe", [None, _Probe(None)])
async def test_organizer_runs_no_test_without_docker(tmp_path, probe):
    report = await _organize(tmp_path, probe)
    assert report.tests_run == []
    assert "Docker" in report.to_dict()["tests_not_run"]


async def test_organizer_reports_each_test_file(tmp_path):
    error = "FAILED tests/test_b.py::test_x - assert 0"
    probe = _Probe(ProjectProbeResult(installed=True, tests_ok=False, error=error))
    report = await _organize(tmp_path, probe)
    assert set(probe.files) >= {"tests/test_a.py", "tests/test_b.py"}
    assert {r.test_file: r.passed for r in report.tests_run} == {
        "test_a.py": True,
        "test_b.py": False,
    }


def test_duplicate_modules_are_the_fixed_ones():
    from orchestrator import app_assembler, app_builder, output_organizer
    from orchestrator.appbuilder import assembler, builder
    from orchestrator.output import organizer

    assert assembler.AppAssembler is app_assembler.AppAssembler
    assert builder.AppBuilder is app_builder.AppBuilder
    assert organizer.OutputOrganizer is output_organizer.OutputOrganizer
    assert organizer.organize_project_output is output_organizer.organize_project_output
