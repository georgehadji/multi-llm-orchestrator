"""One design per site: chosen from the design skills, readable, and given to every section."""

from __future__ import annotations

import json
from types import SimpleNamespace

import httpx
import pytest

from orchestrator.application.web_kinds import add_design_advice
from orchestrator.design.catalogs.product_design import product_designs
from orchestrator.design.taste_skill_loader import TasteSkillLoader
from orchestrator.design.taste_skill_service import TasteSkillService
from orchestrator.design_system import ColorTokens, DesignSystem
from orchestrator.generators import web_fonts, website_design
from orchestrator.generators.website_generator import ClientInfo, WebsiteConfig, WebsiteGenerator
from orchestrator.generators.website_palette import contrast_ratio
from orchestrator.models import Task, TaskType

pytestmark = pytest.mark.unit

_TEXT = "<p>" + "Plain words about the shop. " * 12 + "</p>"
_COLORS = {
    "primary": "#123456",
    "on_primary": "#ffffff",
    "secondary": "#335577",
    "accent": "#aa3311",
    "background": "#fafafa",
    "surface": "#ffffff",
    "surface_alt": "#eeeeee",
    "text_primary": "#cccccc",
    "text_secondary": "#dddddd",
    "border": "#cccccc",
}
_DESIGN = {
    "direction": "Swiss, because a barber shop is precise",
    "signature": "Opening hours as a large timetable",
    "colors": _COLORS,
    "heading_font": {"family": "Archivo", "kind": "sans-serif"},
    "body_font": {"family": "Lora", "kind": "serif"},
    "sections": {"hero": "Text left, timetable right", "elsewhere": "no such section"},
}


def _section(name, extra=""):
    inner = f'<div class="site-width"><h2>Barber</h2>{extra}{_TEXT}</div>'
    return f'<section id="{name}">{inner}</section>'


class _Engine:
    max_concurrency = 1

    def __init__(self, design=None, **answers):
        self.design, self.answers, self.prompts = design or json.dumps(_DESIGN), answers, {}

    async def _execute_task(self, task):
        self.prompts.setdefault(task.id, []).append(task.prompt)
        if task.id.startswith("content_brief"):
            brief = {"value_props": ["Walk in without booking"], "faqs": [{"question": "Parking?"}]}
            return SimpleNamespace(output=json.dumps(brief), cost_usd=0.5)
        if task.id.startswith("website_design"):
            return SimpleNamespace(output=self.design, cost_usd=0.25)
        name = task.id.split("_", 2)[2]
        answers = self.answers.get(name) or [_section(name)]
        return SimpleNamespace(output=answers.pop(0), cost_usd=0.01)


async def _build(tmp_path, engine, system=None, **config):
    system = system or DesignSystem(tone="modern")
    settings = {"image_model": "none", "sections": ["hero", "faq"], "framework": "html", **config}
    result = await WebsiteGenerator(orchestrator_engine=engine).generate(
        design_system=system,
        client_info=ClientInfo(name="Gadini", industry="barber", description="A barber shop"),
        config=WebsiteConfig(description="A barber shop", brand_name="Gadini", **settings),
        output_dir=tmp_path,
    )
    return result, system


@pytest.mark.parametrize("name", ["default", "taste_copywriting", "impeccable", "frontend_design"])
def test_the_skills_are_bundled_whole(name):
    text = TasteSkillLoader().load(name)
    assert text and "truncated for token efficiency" not in text
    assert not text.startswith("---"), "settings of another tool are left out"


def test_every_frontend_task_gets_the_rules_and_the_stylesheet_the_directions():
    def prefix(path):
        task = Task(id="t", type=TaskType.CODE_GEN, prompt="Write it", target_path=path)
        return TasteSkillService().build_prefix(task)

    for path in ("index.html", "components/hero.html", "css/styles.css"):
        assert "<impeccable>" in prefix(path) and "<taste_copywriting>" in prefix(path)
    assert "<frontend_design>" in prefix("css/styles.css")
    assert "<frontend_design>" not in prefix("index.html")


@pytest.mark.parametrize(
    "request_text, kind",
    [
        ("A dental clinic in Thessaloniki", "Dental Practice"),
        ("An online shop with a cart", "E-commerce"),
        ("Gadini barbershop", "Beauty/Spa/Wellness Service"),
    ],
)
def test_the_trade_is_found(request_text, kind):
    assert product_designs(request_text)[0].kind == kind


def test_an_unknown_trade_gives_nothing():
    assert product_designs("Ιατρείο") == []


async def test_the_design_reaches_the_page_and_every_writer(tmp_path):
    engine = _Engine()
    result, system = await _build(tmp_path, engine)
    asked = engine.prompts["website_design_000"][0]
    assert "The eight anchors" in asked and "Beauty/Spa/Wellness Service" in asked
    hero, faq = engine.prompts["section_000_hero"][0], engine.prompts["section_001_faq"][0]
    for prompt in (hero, faq):
        assert "Opening hours as a large timetable" in prompt
        assert "--color-primary: #123456" in prompt
        assert "COMPONENT REFERENCE" not in prompt
    assert "Text left, timetable right" in hero and "Text left" not in faq
    assert "Walk in without booking" in hero and "Parking?" in faq
    css = (tmp_path / "styles.css").read_text(encoding="utf-8")
    assert "--color-primary: #123456" in css
    assert "--font-body: 'Lora', serif" in css.replace('"', "'")
    assert contrast_ratio(system.colors.text_primary, "#fafafa") >= 7
    assert contrast_ratio(system.colors.text_secondary, "#fafafa") >= 4.5
    assert result.total_cost == pytest.approx(0.77)


@pytest.mark.parametrize("answer", ["no JSON", "[]", '{"colors": {"primary": "red"}}'])
async def test_an_unusable_answer_falls_back_to_the_trade(tmp_path, answer):
    result, system = await _build(tmp_path, _Engine(design=answer))
    assert result.success
    assert system.colors.primary == product_designs("barber")[0].colors["primary"]


async def test_given_colours_stay(tmp_path):
    engine = _Engine()
    own = DesignSystem(colors=ColorTokens(primary="#ff0000"))
    _, system = await _build(tmp_path, engine, own)
    assert system.colors.primary == "#ff0000"
    assert "website_design_000" not in engine.prompts


async def test_a_refused_habit_is_written_again_once_and_does_not_reject(tmp_path):
    bad = _section("hero", "<style>h2{background-clip:text}</style>")
    engine = _Engine(hero=[bad, bad])
    result, _ = await _build(tmp_path, engine)
    assert len(engine.prompts["section_000_hero"]) == 2
    assert "gradient" in engine.prompts["section_000_hero"][1]
    assert result.success and result.quality_gate_passed is None


@pytest.mark.parametrize(
    "html, count",
    [
        (
            "<p>Fine → here</p><style>p{font-family: var(--font-body); border-left:1px solid}</style>",
            0,
        ),
        ("<style>.q{border-left: 4px solid red}</style>", 1),
        ("<span>🚀</span>", 1),
        ("<script>const x='🚀'</script>", 0),
        ("<style>h1{font-family:'Inter',sans-serif}</style>", 1),
        ("<style>h1{font-family:inherit} code{font-family: ui-monospace, monospace}</style>", 0),
    ],
)
def test_refused_habits(html, count):
    in_column = f'<div class="site-width">{html}</div>'
    assert len(website_design.refused(in_column)) == count


_MENU = '<header><div class="{}"><b>Gadini</b><nav>Prices</nav></div></header>'


@pytest.mark.parametrize(
    "html, count",
    [
        (_MENU.format("bar site-width") + _section("hero"), 0),
        ("<section>" + _MENU.format("site-width") + "<div class='site-width'>A</div></section>", 0),
        (_MENU.format("bar") + _section("hero"), 1),
        (_MENU.format("site-width") + "<section><p>Text</p></section>", 1),
        ("<section><div class='site-width-wide'>Text</div></section>", 1),
    ],
)
def test_content_outside_the_shared_column_is_refused(html, count):
    assert len(website_design.refused(html)) == count


async def test_sections_share_one_column(tmp_path):
    engine = _Engine(hero=["<section id='hero'>" + _TEXT + "</section>", _section("hero")])
    await _build(tmp_path, engine)
    first, again = engine.prompts["section_000_hero"]
    assert 'class="site-width"' in first
    assert "outside the shared column" in again
    assert ".site-width {" in (tmp_path / "styles.css").read_text(encoding="utf-8")


async def test_headings_share_one_weight_and_size(tmp_path):
    engine = _Engine(design=json.dumps({**_DESIGN, "heading_weight": 800}))
    await _build(tmp_path, engine)
    assert "var(--weight-heading)" in engine.prompts["section_001_faq"][0]
    css = (tmp_path / "styles.css").read_text(encoding="utf-8")
    assert "--weight-heading: 800;" in css and "font-size: var(--text-heading) !important" in css


@pytest.mark.parametrize("loaded, weight", [(["400", "700"], 700), (["400"], 400), ([], 800)])
def test_headings_use_a_loaded_weight(loaded, weight):
    assert website_design.nearest_weight(800, loaded) == weight


@pytest.mark.parametrize(
    "html, shown",
    [
        ("<p>10:00\u201315:30</p>", "<p>10:00\u2060\u2013\u206015:30</p>"),
        ("<p>10:00 to 15:30</p>", "<p>10:00\xa0to\xa015:30</p>"),
        ("<p>Open to all, 2 - 3 chairs</p>", "<p>Open to all, 2 - 3 chairs</p>"),
        ("<script>x='10:00 - 15:30'</script>", "<script>x='10:00 - 15:30'</script>"),
        ('<p title="10:00 - 15:30">A</p>', '<p title="10:00 - 15:30">A</p>'),
        (
            "<style>p{font-variant-numeric:lining-nums tabular-nums}</style>",
            "<style>p{font-variant-numeric:lining-nums}</style>",
        ),
        (
            "<style>p{font-feature-settings:'tnum' 1, 'kern'}</style>",
            "<style>p{font-feature-settings:'tnum' 0, 'kern'}</style>",
        ),
    ],
)
def test_times_are_shown_as_written(html, shown):
    assert website_design.set_times(html) == shown


async def test_the_design_plans_the_pictures_and_says_what_they_show(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setattr(WebsiteGenerator, "_generate_images", AsyncMock())
    engine = _Engine(design=json.dumps({**_DESIGN, "picture": "Steel scissors in low light"}))
    await _build(tmp_path, engine, image_model="auto")
    assert (
        "one picture for each of these sections: hero, faq"
        in engine.prompts["website_design_000"][0]
    )
    assert "Steel scissors in low light" in engine.prompts["section_000_hero"][0]


async def test_the_planned_picture_is_what_is_made(tmp_path):
    asked = []

    class _Images:
        async def generate(self, prompt, **_):
            asked.append(prompt)

    (tmp_path / "components").mkdir()
    (tmp_path / "components/hero.html").write_text('<img src="public/images/hero-bg.webp">')
    config = WebsiteConfig(framework="html", sections=["hero"], image_model="any")
    config.design.picture = "Steel scissors in low light"
    await WebsiteGenerator()._generate_images_llm(tmp_path, config, DesignSystem(), _Images())
    assert sum("Steel scissors" in prompt for prompt in asked) == 1


def test_writers_are_told_which_weights_are_loaded():
    face = "@font-face {{ font-family: 'Lora'; font-style: normal; font-weight: {}; src: url(x) }}"
    css = "\n".join(face.format(w) for w in (700, 400, 400))
    assert web_fonts.loaded_weights(css) == {"Lora": ["400", "700"]}
    tokens = WebsiteGenerator._static_site_tokens(DesignSystem(), WebsiteConfig(font_css=css))
    assert "Lora is loaded in the weights 400, 700." in tokens


async def test_fonts_are_saved_beside_the_page(tmp_path, monkeypatch, real_fonts):
    face = "/* {} */\n@font-face {{ font-family: 'Lora'; src: url(https://fonts.gstatic.com/{}.woff2); }}"
    sheet = "\n".join(face.format(a, a) for a in ("greek", "latin", "vietnamese"))

    def answer(request):
        if "gstatic" in request.url.host:
            return httpx.Response(200, content=b"font")
        known = "Lora" in str(request.url) and "500" not in str(request.url)
        return httpx.Response(200, text=sheet) if known else httpx.Response(400)

    client = httpx.AsyncClient
    monkeypatch.setattr(
        web_fonts.httpx,
        "AsyncClient",
        lambda **kw: client(transport=httpx.MockTransport(answer), **kw),
    )
    css = await web_fonts.save_fonts(["Lora", "No Such Font", "Arial"], tmp_path)
    assert sorted(f.name for f in (tmp_path / "fonts").iterdir()) == [
        "lora-greek-0.woff2",
        "lora-latin-1.woff2",
    ]
    assert "url(fonts/lora-greek-0.woff2)" in css and "https://" not in css


def test_the_first_stylesheet_of_a_plan_chooses_the_design():
    def task(path):
        return Task(id=path, type=TaskType.CODE_GEN, prompt="Write it.", target_path=path)

    tasks = {p: task(p) for p in ("index.html", "css/styles.css", "css/print.css")}
    add_design_advice(tasks, "An online shop for shoes in plain HTML")
    assert "E-commerce" in tasks["css/styles.css"].prompt
    assert tasks["index.html"].prompt == tasks["css/print.css"].prompt == "Write it."


async def test_a_planned_site_gets_the_advice(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    from orchestrator.application import decomposer_service as service
    from orchestrator.models import Model

    plan = {
        path: Task(id=path, type=TaskType.CODE_GEN, prompt="Write it.", target_path=path)
        for path in ("index.html", "css/styles.css")
    }
    monkeypatch.setattr(service, "_structured_plan", AsyncMock(return_value=plan))
    monkeypatch.setattr(service, "plan_gaps", lambda *_: [])
    tasks = await service.decompose_project(
        project="A website for a dental clinic in plain HTML",
        criteria="It works",
        model=Model.GPT_4O_MINI,
        client=MagicMock(),
        decomposer=MagicMock(),
        policy=None,
        api_health={},
        record_failure_fn=MagicMock(),
        charge_fn=MagicMock(),
    )
    assert "Dental Practice" in tasks["css/styles.css"].prompt
