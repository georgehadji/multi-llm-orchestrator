"""A plain HTML, CSS and JavaScript site from its plan to its tests in a real browser.

Only the models are stand-ins.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from orchestrator.application.plan_check import plan_gaps
from orchestrator.application.project_finisher import DeliveryReport, ProjectFinisher
from orchestrator.application.project_layout import share_layout
from orchestrator.application.project_runner import _detect_primary_language
from orchestrator.application.static_site import StaticSite
from orchestrator.application.web_kinds import web_kind
from orchestrator.application.web_project import WebStack
from orchestrator.budget import Budget
from orchestrator.cache import DiskCache
from orchestrator.domain.ports import ProjectProbeResult
from orchestrator.engine import Orchestrator
from orchestrator.entrypoints.cli_dispatch import _closing, _finish_planned
from orchestrator.infrastructure.llm_client import APIResponse
from orchestrator.infrastructure.sandboxes.docker_sandbox import _docker_available
from orchestrator.infrastructure.sandboxes.project_probe import DockerProjectProbe, _write
from orchestrator.infrastructure.state import StateManager
from orchestrator.models import Model, ProjectStatus, Task, TaskType
from orchestrator.output_writer import write_output_dir
from orchestrator.project_mgmt.planned import write_planned_project

from .test_third_trial_faults import _plan, _result, _state

pytestmark = pytest.mark.integration

REQUEST = (
    "Build an online shop in plain HTML, CSS and vanilla JavaScript. No React, no framework, "
    "no build step. Cart and checkout work in the browser"
)
SITE = StaticSite()


def _page(title: str, body: str, script: str) -> str:
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="css/styles.css">
</head>
<body>
<nav><a href="index.html">Home</a> <a href="product.html?id=1">Shirt</a> <a href="#main">Skip</a></nav>
<main id="main"><h1>{title}</h1>{body}</main>
<script type="module" src="js/{script}"></script>
</body>
</html>"""


SHOP = {
    "css/styles.css": "body { margin: 0; background: url('../images/shirt.svg') no-repeat; } "
    "#products { min-height: 20rem; }",
    "images/shirt.svg": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 9 9"><path d="M0 0h9v9z"/></svg>',
    "data/products.json": '[{"id": "1", "name": "Shirt", "price": 20, "image": "images/shirt.svg"}]',
    "js/cart.js": "export const total = (lines) => lines.reduce((sum, l) => sum + l.price * l.count, 0);",
    "js/products.js": """
// Loads from '/old/place.json' no longer.
export async function loadProducts() {
  const answer = await fetch(new URL('../data/products.json', import.meta.url));
  return answer.json();
}""",
    "js/home.js": """
import { loadProducts } from './products.js';
import { total } from './cart.js';

const list = document.querySelector('#products');
for (const product of await loadProducts()) {
  const item = document.createElement('li');
  item.textContent = `${product.name}: ${total([{ price: product.price, count: 1 }])}`;
  list.append(item);
}""",
    "js/product.js": """
import { loadProducts } from './products.js';

const id = new URLSearchParams(location.search).get('id');
const product = (await loadProducts()).find((p) => p.id === id);
document.querySelector('#name').textContent = product ? product.name : 'Choose a product first';""",
    "index.html": _page(
        "Shop", '<ul id="products"></ul><img src="images/shirt.svg" alt="">', "home.js"
    ),
    "product.html": _page("Product", '<p id="name"></p>', "product.js"),
    "tests/cart.test.js": """
import test from 'node:test';
import assert from 'node:assert/strict';
import { total } from '../js/cart.js';

test('adds up the cart', () => assert.equal(total([{ price: 20, count: 2 }]), 40));""",
}


def _check(path: str, text: str) -> list[str]:
    return [str(problem) for problem in SITE.check({**SHOP, path: text}, {})]


@pytest.mark.parametrize(
    ("request_text", "kind"),
    [
        (REQUEST, StaticSite),
        ("A landing page for a dentist", StaticSite),
        ("A static website. Start it with python -m http.server", StaticSite),
        ("A website with Django", type(None)),
        ("A website with React", type(None)),
        ("A Python script that checks a website for dead links", type(None)),
        ("A REST API in FastAPI", type(None)),
        ("A Next.js 14 storefront, not plain HTML", WebStack),
        ("A plain HTML website instead of Next.js", StaticSite),
    ],
)
def test_which_requests_are_plain_sites(request_text, kind):
    assert type(web_kind(request_text)) is kind


def test_the_plan_writes_scripts_then_pages_then_styles():
    assert _detect_primary_language(REQUEST) == "html"
    tasks = {
        path: Task(id=path, type=TaskType.CODE_GEN, prompt="x", target_path=f"./{path}")
        for path in [*reversed(SHOP), "package.json"]
    }
    tasks["index.html"].dependencies = ["css/styles.css"]  # the plan may say the opposite
    SITE.place(tasks)
    assert plan_gaps(tasks, REQUEST, SITE) == []
    assert share_layout(tasks, REQUEST) and "package.json" not in tasks
    assert "js/home.js" in tasks["index.html"].dependencies
    assert "css/styles.css" not in tasks["index.html"].dependencies
    assert {"index.html", "product.html", "js/home.js"} <= set(tasks["css/styles.css"].dependencies)
    assert "css/styles.css" not in tasks["tests/cart.test.js"].dependencies
    assert "no CDN" in str(tasks["index.html"].context)
    del tasks["index.html"]
    assert any("home page" in gap for gap in plan_gaps(tasks, REQUEST, SITE))


def test_a_sound_site_has_no_problems():
    assert [str(p) for p in SITE.check(SHOP, {})] == []
    assert json.loads(SITE.settings(SHOP)["package.json"]).keys() == {"private", "type", "scripts"}


@pytest.mark.parametrize(
    ("path", "text", "said"),
    [
        ("a.html", SHOP["index.html"].replace("js/home.js", "js/main.js"), "uses js/main.js"),
        ("a.html", SHOP["index.html"].replace("product.html?id=1", "sale.html#top"), "sale.html"),
        (
            "a.html",
            SHOP["index.html"].replace("css/styles.css", "https://cdn.x.com/a.css"),
            "another website",
        ),
        ("a.html", SHOP["index.html"].replace("viewport", "x"), "viewport"),
        ("a.css", "@import 'https://fonts.googleapis.com/css2?family=Inter';", "another website"),
        (
            "css/a.css",
            "a { background: url(images/shirt.svg) }",
            "css/a.css: uses images/shirt.svg",
        ),
        ("js/a.js", "import { sum } from './cart.js';", "which exports total"),
        ("js/a.js", "import { total } from './cart';", "imports ./cart, which is no file"),
        ("js/a.js", "import _ from 'lodash';", "a browser finds only files"),
        ("js/a.js", "fetch('https://api.x.com/v1')", "another website"),
        ("js/a.js", "location.href = 'checkout.html';", "names checkout.html"),
        ("js/a.js", "location.href = 'product.html?id=2'; const a = `images/${x}.svg`;", ""),
        ("data/a.json", '[{"image": "images/coat.svg"}]', "names images/coat.svg"),
        ("data/a.json", "[1,]", "no valid JSON"),
        ("images/a.svg", "<svg><path></svg>", "no valid SVG"),
    ],
)
def test_what_does_not_fit_together_is_found(path, text, said):
    found = _check(path, text)
    assert any(said in problem for problem in found) if said else not found


def test_the_report_says_what_was_not_tested():
    skipped = DeliveryReport(web=SITE).lines()
    assert [line.count("not tested") for line in skipped] == [1, 1]
    opened = DeliveryReport(web=SITE, probe=ProjectProbeResult(installed=True, started=True))
    assert "not tested, the project has none" in " ".join(opened.lines())


@pytest.mark.parametrize("wanted", ["Unit tests cover the cart", "Nothing else"])
async def test_tests_for_node_count_as_tests(wanted):
    state = _state(SHOP)
    state.success_criteria = wanted
    report = await ProjectFinisher(AsyncMock(), Budget()).finish(state)
    assert report.ok, report.lines()
    untested = {path: text for path, text in SHOP.items() if "test" not in path}
    state = _state(untested)
    state.success_criteria = wanted
    report = await ProjectFinisher(AsyncMock(), Budget()).finish(state)
    assert report.ok is (wanted == "Nothing else")
    tasks = {p: Task(id=p, type=TaskType.CODE_GEN, prompt="x", target_path=p) for p in untested}
    assert bool(plan_gaps(tasks, wanted, SITE)) is not report.ok


def test_data_planned_as_another_type_can_be_repaired():
    tasks = {p: Task(id=p, type=TaskType.CODE_GEN, prompt="x", target_path=p) for p in SHOP}
    tasks["data/products.json"].type = TaskType.DATA_EXTRACT
    tasks["check"] = Task(id="check", type=TaskType.EVALUATE, prompt="x", target_path="js/cart.js")
    assert share_layout(tasks, REQUEST)
    assert tasks["data/products.json"].type == TaskType.CODE_GEN
    assert tasks["check"].type == TaskType.EVALUATE
    assert "You write data/products.json" in str(tasks["data/products.json"].context)
    assert "index.html" in tasks["product.html"].dependencies


def test_written_files_have_the_same_line_endings_everywhere(tmp_path, monkeypatch):
    """Windows turned each line ending into two characters, and then into three."""
    ends = []
    write = Path.write_text

    def note(self, text, *args, newline=None, **kwargs):
        ends.append(newline)
        return write(self, text, *args, newline=newline, **kwargs)

    monkeypatch.setattr(Path, "write_text", note)
    write_planned_project(tmp_path, _state(SHOP))
    _write(tmp_path, {"a.html": "x"})
    assert set(ends) == {"\n"}


@pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")
async def test_the_browser_finds_what_jumps_and_what_is_out_of_view():
    tall = '<nav><ol><li>Home</li></ol></nav><img src="images/shirt.svg" alt="" style="width:100%">'
    state = _state(
        {
            **SHOP,
            "css/styles.css": "body { margin: 0; }",
            "js/home.js": """
const list = document.querySelector('#products');
await new Promise((done) => setTimeout(done, 100));
for (let n = 0; n < 30; n += 1) list.append(Object.assign(document.createElement('li'), { textContent: n }));""",
            "index.html": SHOP["index.html"].replace(
                '<img src="images/shirt.svg" alt="">', "<p>More</p>" * 20
            ),
            "product.html": _page("Product", f"{tall}<button>Add to cart</button>", "cart.js"),
        }
    )
    problems, _ = await ProjectFinisher(AsyncMock(), Budget(), DockerProjectProbe())._look(state)
    (problem,) = problems
    assert problem.path == "css/styles.css"
    assert "index.html: at 1440 pixels wide: the content moves" in problem.message
    assert "fill in: ul#products" in problem.message
    assert "product.html: at 1440 pixels wide: the buy button is" in problem.message
    assert "375 pixels wide: the buy button" not in problem.message
    assert "shows list numbers" in problem.message


@pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")
async def test_the_browser_finds_what_reading_the_files_does_not():
    broken = {
        **SHOP,
        "js/home.js": "document.querySelector('#nothing').append('x');",
        "js/product.js": "const a = ;",
        "css/styles.css": "main { width: 900px; }",
        "blank.html": _page("x", "", "cart.js")
        .replace("<h1>x</h1>", "")
        .replace("nav>", "template>"),
        "js/cart.js": "export const total = () => 1;",
    }
    state = _state(broken)
    finisher = ProjectFinisher(AsyncMock(), Budget(), DockerProjectProbe())
    problems, probe = await finisher._look(state)
    assert probe is not None and (probe.started, probe.tests_ok) == (False, False)
    said = {problem.path: problem.message for problem in problems}
    assert "null" in said["js/home.js"]
    assert "SyntaxError" in said["js/product.js"]
    assert "scrolls sideways, because of <main" in said["css/styles.css"]
    assert "shows no text" in said["blank.html"]
    assert "tests fail (0 passed, 1 failed)" in said["tests/cart.test.js"]
    assert "product.html" not in said


# One page for each product, written by the site's own script.
PAGED = {
    **{path: text for path, text in SHOP.items() if path not in ("product.html", "js/product.js")},
    "index.html": SHOP["index.html"].replace("product.html?id=1", "products/shirt.html"),
    "data/products.json": json.dumps(
        [{"slug": name, "name": name, "price": 20} for name in ("shirt", *"abcdefg")]
    ),
    "templates/product.html": _page("{{name}}", "<p>{{price}}</p>", "cart.js")
    .replace('"css/', '"../css/')
    .replace('"js/', '"../js/')
    .replace("index.html", "../index.html")
    .replace("product.html?id=1", "shirt.html"),
    "scripts/build-pages.js": """
import { mkdir, readFile, writeFile } from 'node:fs/promises';

const root = new URL('../', import.meta.url);
const products = JSON.parse(await readFile(new URL('data/products.json', root), 'utf8'));
const template = await readFile(new URL('templates/product.html', root), 'utf8');
await mkdir(new URL('products/', root), { recursive: true });
for (const product of products) {
  const page = template.replaceAll('{{name}}', product.name).replaceAll('{{price}}', product.price);
  await writeFile(new URL(`products/${product.slug}.html`, root), page);
}
await writeFile(new URL('index.html', root), 'not allowed');
console.log('done');""",
}


def test_the_page_script_is_planned_like_a_page():
    assert "scripts/build-pages.js" in SITE.planning_rules
    tasks = {p: Task(id=p, type=TaskType.CODE_GEN, prompt="x", target_path=p) for p in PAGED}
    assert share_layout(tasks, REQUEST)
    assert "index.html" in tasks["scripts/build-pages.js"].dependencies
    assert "scripts/build-pages.js" in tasks["css/styles.css"].dependencies
    # The pages are not there yet, so a link to one is no fault.
    assert SITE.check(PAGED, tasks) == []


@pytest.mark.parametrize(
    ("written", "said"),
    [
        ((None, "Error: boom"), "boom"),
        (({"index.html": "x", "css/a.html": "x"}, ""), "writes no page"),
        (({"products/shirt.html": "x"}, ""), "no page in products/ for: a, b"),
    ],
)
async def test_a_page_script_that_does_not_do_its_job_is_repaired(written, said):
    probe = AsyncMock()
    probe.run_page_script.return_value = written
    made, problems = await SITE.make_pages(probe, PAGED)
    assert problems and problems[0].path == "scripts/build-pages.js" and said in str(problems[0])
    assert "index.html" not in made


def test_a_fault_in_a_made_page_is_repaired_in_the_script():
    state = _state(PAGED)
    page = PAGED["templates/product.html"].replace("../css/", "css/")
    (problem,) = SITE.check({**PAGED, "products/shirt.html": page}, state.tasks)
    assert problem.path == "scripts/build-pages.js" and "products/shirt.html uses css/" in str(
        problem
    )
    page = PAGED["templates/product.html"].replace("shirt.html", "gone.html")
    problems = SITE.check({**PAGED, "products/shirt.html": page}, state.tasks)
    assert problems and not any(problem.missing for problem in problems)


@pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")
async def test_product_pages_are_made_checked_and_delivered(tmp_path):
    state = _state(PAGED)
    state.project_description = REQUEST
    report = await ProjectFinisher(AsyncMock(), Budget(), DockerProjectProbe()).finish(state)
    assert report.ok and report.probe is not None and report.probe.started, report.lines()
    assert len(report.made) == 8 and "index.html" not in report.made
    path = write_output_dir(state, str(tmp_path), project_id="p", delivery=report)
    assert "<h1>shirt</h1>" in (path / "products/shirt.html").read_text()
    assert "not allowed" not in (path / "index.html").read_text()
    assert "node scripts/build-pages.js" in (path / "README.md").read_text()


@pytest.mark.skipif(not _docker_available(), reason="needs a running Docker")
async def test_a_shop_is_planned_written_opened_and_tested(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("ORCH_CACHE_HOME", str(tmp_path / "cache"))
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
    written = []

    async def answer(*, messages, **_kwargs):
        prompt = "\n".join(message["content"] for message in messages)
        file = re.search(r"You write (\S+)\. Your answer", prompt)
        if "Break down the given project" in prompt:
            assert "one website of plain HTML" in prompt and "MUST produce" not in prompt
            text = _plan(*SHOP)
        elif file and "Judge that file only" not in prompt:
            assert "MUST be valid" not in prompt
            written.append(file[1])
            text = f"```{file[1].rsplit('.')[-1]}\n{SHOP[file[1]].strip()}\n```"
        else:
            text = '{"score": 0.95, "issues": []}'
        return APIResponse(text=text, model=Model.GPT_4O_MINI, cost_usd=0.01)

    orch.client._dispatch = answer
    async with _closing(orch):
        state = await orch.run_project(REQUEST, "The cart adds up", project_id="p")
    report = orch.delivery
    assert report is not None and report.ok, report and report.lines()
    assert report.probe is not None and report.probe.started and report.probe.tests_passed == 1
    assert state.status == ProjectStatus.SUCCESS
    assert sorted(written) == sorted(SHOP)
    path = write_output_dir(state, str(tmp_path / "out"), project_id="p", delivery=report)
    await _finish_planned(path, report)
    assert "at phone and desktop width: yes" in capsys.readouterr().out
    readme = (path / "README.md").read_text()
    assert "python -m http.server 8000" in readme and "pip install" not in readme
    made = {str(p.relative_to(path)) for p in path.rglob("*") if p.is_file()}
    assert {*SHOP, "package.json"} <= made and "requirements.txt" not in made
    for name in SHOP:
        assert (path / name).read_text().strip()


async def test_every_broken_file_is_repaired():
    state = _state(SHOP)
    log = "FOUND index.html oops (js/home.js:3)\nFOUND product.html at 375 pixels wide: no text"
    probe = AsyncMock()
    probe.try_out_site.side_effect = [
        ProjectProbeResult(installed=True, started=False, error=log),
        ProjectProbeResult(installed=True, started=True, tests_ok=True),
    ]
    asked = []

    async def write(task: Task):
        asked.append(task.target_path)
        assert "index.html has the ids: main, products" in task.revision_context
        return _result(task.id, SHOP[task.target_path])

    report = await ProjectFinisher(write, Budget(), probe).finish(state)
    assert report.ok and sorted(asked) == ["js/home.js", "product.html"]
