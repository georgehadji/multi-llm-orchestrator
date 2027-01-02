"""Faults of the first paid website build: each of these shipped in one page."""

from __future__ import annotations

import os
import subprocess
import sys
from importlib.util import find_spec
from types import SimpleNamespace

import pytest

from orchestrator.design_system import DesignSystem
from orchestrator.generators import html_sections as hs
from orchestrator.generators.site_facts import gives_contact, invented_facts
from orchestrator.generators.website_generator import ClientInfo, WebsiteConfig, WebsiteGenerator
from orchestrator.quality.preflight import PreflightValidator

pytestmark = pytest.mark.unit

_TEXT = "<p>" + "Plain words about the shop. " * 12 + "</p>"
_HERO = f'<section id="top-part"><h1>Barber</h1><a href="#services">Services</a>{_TEXT}</section>'
_SERVICES = f'<section id="services-section"><h2>Services</h2>{_TEXT}</section>'


class _Engine:
    max_concurrency = 1

    def __init__(self, **answers):
        self.answers = {k: list(v) for k, v in answers.items()}
        self.prompts = {}

    async def _execute_task(self, task):
        if task.id.startswith("content_brief"):
            return SimpleNamespace(output='{"tagline": "Cut with care"}', cost_usd=0.5)
        name = task.id.split("_", 2)[2]
        self.prompts.setdefault(name, []).append(task.prompt)
        return SimpleNamespace(output=self.answers[name].pop(0), cost_usd=0.01)


async def _build(tmp_path, engine, **config):
    settings = {
        "image_model": "none",
        "sections": ["hero", "services"],
        "description": "A barber shop",
        **config,
    }
    return await WebsiteGenerator(orchestrator_engine=engine).generate(
        design_system=DesignSystem(tone="modern"),
        client_info=ClientInfo(name="Gadini", industry="barber", description="A barber shop"),
        config=WebsiteConfig(framework="html", brand_name="Gadini", **settings),
        output_dir=tmp_path,
    )


def test_strip_comments_keeps_scripts_and_styles():
    html = "<p>a</p><!-- def secret(): pass --><script>x='<!--k-->'</script>"
    assert hs.strip_comments(html) == "<p>a</p><script>x='<!--k-->'</script>"


@pytest.mark.parametrize(
    "end", ["</section>", "</section>\n</body>\n</html>", "</section><style>a{}</style>"]
)
def test_a_finished_answer_is_not_cut_off(end):
    html = "<section>It's the barber's own" + _TEXT + end
    assert not hs.looks_cut_off(html)
    assert not [w for w in WebsiteGenerator._sanitize_output(html)[1] if "truncated" in w]


@pytest.mark.parametrize("html", ["<section><p>Half a sen", "<section><p>x</p>", "<style>a{}"])
def test_an_unfinished_answer_is_cut_off(html):
    assert hs.looks_cut_off(html)


def test_forms_need_a_receiver():
    assert hs.needs_server("<form><input></form>")
    assert hs.needs_server("<script>fetch('/api/contact')</script>")
    assert not hs.needs_server('<form action="mailto:a@b.gr"><input></form>')


def test_a_section_keeps_its_name_and_links_to_it_survive():
    parts = dict(
        hs.namespace_ids(
            [
                ("hero", '<div id="services"></div><a href="#services">x</a>'),
                ("services", '<section id="services"></section>'),
            ]
        )
    )
    assert parts["hero"] == '<div id="hero-services"></div><a href="#services">x</a>'
    assert parts["services"] == '<section id="services"></section>'


def test_labels_follow_a_renamed_field():
    field = '<label for="email">E</label><input id="email" aria-describedby="hint email">'
    parts = dict(hs.namespace_ids([("contact", field), ("footer", '<input id="email">')]))
    assert 'for="contact-email"' in parts["contact"]
    assert 'aria-describedby="hint contact-email"' in parts["contact"]


def test_images_resolve_to_real_files_or_disappear():
    find = {"hero-bg": "public/images/hero-bg.svg"}.get
    text = '<img src="/public/images/hero-bg.webp"><img src="public/images/gone.webp" alt="">'
    assert hs.resolve_images(text, find) == '<img src="public/images/hero-bg.svg">'
    assert hs.resolve_images("a{background:url('public/images/gone.webp')}", find) == (
        "a{background:none}"
    )


async def test_the_page_links_hold_and_only_the_page_is_delivered(tmp_path):
    hero = _HERO + "<!-- import flask -->"
    result = await _build(tmp_path, _Engine(hero=[hero], services=[_SERVICES]))
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert 'id="services"' in html
    assert "flask" not in html
    assert "Cut with care" in html.split("</title>")[0]
    assert not (tmp_path / "components").exists()
    assert result.quality_gate_passed is None
    assert result.total_cost == pytest.approx(0.52), "the brief is paid for too"


async def test_writers_know_the_sections_and_that_there_is_no_server(tmp_path):
    engine = _Engine(hero=[_HERO], services=[_SERVICES])
    await _build(tmp_path, engine)
    prompt = engine.prompts["hero"][0]
    assert "#hero, #services" in prompt
    assert "rate limiting" not in prompt and "backend API handler" not in prompt


@pytest.mark.parametrize("fault", ["<form><input></form>", '<a href="#nowhere">x</a>'])
async def test_a_part_that_cannot_work_rejects_the_site(tmp_path, fault):
    bad = _SERVICES.replace("</section>", fault + "</section>")
    result = await _build(tmp_path, _Engine(hero=[_HERO], services=[bad, bad]))
    assert result.quality_gate_passed is False
    assert result.broken_parts


async def test_only_used_images_are_bought_and_their_cost_counts(tmp_path, monkeypatch):
    from orchestrator.infrastructure import image_client

    made = []

    class _Client:
        def __init__(self, **_):
            pass

        async def generate(self, output_path, **_):
            made.append(output_path.stem)
            output_path.write_bytes(b"x")
            return SimpleNamespace(success=True, mime_type="", error=None, cost_usd=0.1)

    monkeypatch.setattr(image_client, "ImageGenClient", _Client)
    hero = _HERO.replace("<h1>", '<img src="public/images/hero-bg.webp" alt="Chair"><h1>')
    engine = _Engine(hero=[hero], services=[_SERVICES])
    result = await _build(tmp_path, engine, image_model="auto")
    # Pillow is optional; with it, the share preview is cut from the hero picture.
    preview = [] if find_spec("PIL") else ["og-image"]
    assert sorted(made) == ["apple-touch-icon", "favicon", "hero-bg", *preview]
    assert "public/images/hero-bg.webp" in engine.prompts["hero"][0]
    assert result.total_cost == pytest.approx(0.52 + 0.1 * len(made))
    assert "public/images/hero-bg." in (tmp_path / "index.html").read_text(encoding="utf-8")


def test_image_client_reads_what_was_billed():
    from orchestrator.infrastructure.image_client import ImageGenClient

    data = {"choices": [{"message": {"content": "http://x/y.svg"}}], "usage": {"cost": 0.21}}
    assert ImageGenClient(api_key="k")._parse_response(data, None).cost_usd == 0.21


@pytest.mark.parametrize("answer", ["<section><p>Hi</p></section>", '{"headlines": {}}'])
def test_preflight_accepts_markup_and_json_as_code(answer):
    check = PreflightValidator()._check_format(answer, {"task_type": "code_generation"})
    assert check.passed


def test_the_process_ends_after_a_build():
    """An open cache keeps a thread alive, and with it the finished command."""
    code = (
        "import asyncio\n"
        "from orchestrator.generators.site_engine import build_site_engine\n"
        "from orchestrator.generators.website_generator import WebsiteGenerator\n"
        "async def main():\n"
        "    site = WebsiteGenerator(orchestrator_engine=build_site_engine())\n"
        "    for cache in (site._engine.cache, site._get_cache()):\n"
        "        await cache.get('x', '', 1, '', 0.0)\n"
        "    await site.aclose()\n"
        "asyncio.run(main())\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        timeout=60,
        env={**os.environ, "OPENROUTER_API_KEY": "sk-test-dummy"},
    )
    assert done.returncode == 0


def test_the_content_sits_in_one_main_landmark():
    parts = [("header", "h"), ("hero", "a"), ("about", "b"), ("footer", "f")]
    assert [p.strip() for p in hs.add_main_landmark(parts)] == [
        "h",
        "<main>",
        "a",
        "b",
        "</main>",
        "f",
    ]
    assert hs.add_main_landmark([("hero", "<main>a</main>")]) == ["<main>a</main>"]


async def test_a_site_with_an_address_gets_discovery_files(tmp_path):
    engine = _Engine(hero=[_HERO], services=[_SERVICES])
    await _build(tmp_path, engine, site_url="https://gadini.example/")
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert "<main>" in html
    assert "frame-ancestors" not in html and "X-Frame-Options" not in html
    assert "https://gadini.example/sitemap.xml" in (tmp_path / "robots.txt").read_text()
    assert "<loc>https://gadini.example/</loc>" in (tmp_path / "sitemap.xml").read_text()


def test_the_design_review_sees_the_whole_section_and_survives_an_empty_score():
    from orchestrator.design.design_rubric import DefaultDesignRubric

    assert "THE-END" in DefaultDesignRubric().build("brief", "<p>" + "x" * 9000 + "THE-END")
    assert DefaultDesignRubric.parse_score('{"score": null}') == 0.5


async def test_a_content_brief_gets_no_design_review():
    from orchestrator.engine_core.stages.design_critique import DesignCritiqueStage

    ctx = SimpleNamespace(
        output='{"tagline": "x"}',
        task=SimpleNamespace(prompt="Write the brief for a website landing page", target_path=""),
        reviewer_model="r",
    )
    assert await DesignCritiqueStage(client=None).process(ctx) is ctx


@pytest.mark.parametrize(
    ("text", "given"),
    [
        ("Call 2310 123 456", True),
        ("Call +30 2310 123456", True),
        ("a@b.gr", True),
        ("Shop", False),
    ],
)
def test_contact_details_are_recognised(text, given):
    assert gives_contact(text) is given


def test_a_section_keeps_its_header_element():
    """The pattern for <head> also took <header>, and with it the layout that hangs on it."""
    section = '<section><header class="top"><h2>Services</h2></header><p>x</p></section>'
    parts = WebsiteGenerator._extract_html_component_parts(section)
    assert '<header class="top"><h2>Services</h2></header>' in parts["body_inner"]


def test_the_page_description_ends_at_a_sentence():
    first = "A barber shop in Thessaloniki."
    assert hs.page_description(f"{first} {'Word ' * 40}hello@shop.example") == first
    cut = hs.page_description("word " * 60)
    assert cut.endswith("word…") and len(cut) <= 160
    assert hs.page_description("Short") == "Short"


async def test_a_site_has_a_not_found_page_with_a_way_back_and_the_phone(tmp_path):
    call = '<a href="tel:+302310000123">+30 2310 000 123</a>'
    services = _SERVICES.replace("</section>", f"{call}</section>")
    engine = _Engine(hero=[_HERO], services=[services])
    await _build(
        tmp_path,
        engine,
        site_url="https://shop.example/barber",
        description="A barber shop. Phone: +30 2310 000 123",
    )
    page = (tmp_path / "404.html").read_text(encoding="utf-8")
    assert 'href="/barber/"' in page and 'href="/barber/styles.css"' in page
    assert call in page
    assert "noindex" in page and "<main" in page and page.count("<h1") == 1


async def test_contact_and_footer_writers_are_told_what_to_publish(tmp_path):
    contact = _SERVICES.replace("services", "contact")
    footer = f'<footer id="footer"><h2>Gadini</h2>{_TEXT}</footer>'
    hero = _HERO.replace("#services", "#contact")
    engine = _Engine(hero=[hero], contact=[contact], footer=[footer])
    await _build(tmp_path, engine, sections=["hero", "contact", "footer"])
    assert "openingHoursSpecification" in engine.prompts["contact"][0]
    assert "tel:" in engine.prompts["footer"][0]


def test_structured_data_is_checked_for_invented_contacts():
    data = '<script type="application/ld+json">{"telephone": "+30 2310 999 888"}</script>'
    assert invented_facts(data, "A barber shop") == ["phone number +30 2310 999 888"]
    assert invented_facts(data, "Call +30 2310 999888") == []


def test_the_design_reviewer_gets_the_whole_brief():
    from orchestrator.design.design_rubric import DefaultDesignRubric

    assert "BRIEF-END" in DefaultDesignRubric().build("x" * 2000 + "BRIEF-END", "<p></p>")


def test_only_the_first_image_loads_early():
    lazy = '<img src="a" loading="lazy">'
    assert hs.load_first_image_early(["<p>x</p>", lazy + lazy]) == [
        "<p>x</p>",
        '<img src="a">' + lazy,
    ]


def test_the_not_found_page_has_the_icon(tmp_path):
    icon = '  <link rel="icon" href="public/images/favicon.svg">'
    hs.write_not_found_page(tmp_path, "Shop", "https://x.example/sub", "", [icon])
    assert 'href="/sub/public/images/favicon.svg"' in (tmp_path / "404.html").read_text("utf-8")
