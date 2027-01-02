"""The website builder fails on missing sections, keeps data from training, and invents nothing."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from types import SimpleNamespace

import pytest

from orchestrator.design_system import DesignSystem
from orchestrator.generators.site_facts import DEFAULT_SECTIONS, FACTS_RULE, invented_facts
from orchestrator.generators.website_generator import (
    ClientInfo,
    WebsiteConfig,
    WebsiteGenerator,
)

pytestmark = pytest.mark.unit

_DESCRIPTION = (
    "Dental clinic in Thessaloniki. Cleaning costs €50. Call +30 2310 123456. "
    'Maria K. wrote: "Gentle and always on time."'
)
_GOOD = "<section><h2>Care for your teeth</h2><p>{}</p></section>".format("Plain text. " * 40)


class _Engine:
    """Answers each section with the next canned answer, and keeps the prompts."""

    max_concurrency = 1

    def __init__(self, **answers):
        self.answers = {k: list(v) for k, v in answers.items()}
        self.prompts: dict[str, list[str]] = {}

    async def _execute_task(self, task):
        if task.id.startswith("content_brief"):
            self.prompts.setdefault("brief", []).append(task.prompt)
            brief = {"headlines": {}, "social_proof": [{"name": "Sarah", "quote": "Wow"}]}
            return SimpleNamespace(output=json.dumps(brief), cost_usd=0.0)
        name = task.id.split("_", 2)[2]
        self.prompts.setdefault(name, []).append(task.prompt)
        queue = self.answers.get(name) or [_GOOD]
        return SimpleNamespace(output=queue.pop(0), cost_usd=0.01)


async def _build(tmp_path, engine, *, description=_DESCRIPTION, **config):
    settings = {
        "framework": "html",
        "sections": ["hero", "about"],
        "image_model": "none",
        "description": description,
        "brand_name": "Smile",
        **config,
    }
    return await WebsiteGenerator(orchestrator_engine=engine).generate(
        design_system=DesignSystem(tone="modern"),
        client_info=ClientInfo(name="Smile", industry="dental", description=description),
        config=WebsiteConfig(**settings),
        output_dir=tmp_path,
    )


def _tags(page):
    """Attributes of every tag, whatever the layout: prettier rewrites the page where installed."""
    tags = []
    parser = HTMLParser()
    parser.handle_starttag = lambda tag, attrs: tags.append((tag, dict(attrs)))
    parser.feed(page)
    return tags


class TestMissingSections:
    async def test_complete_build_succeeds(self, tmp_path):
        result = await _build(tmp_path, _Engine())
        assert result.success is True
        assert result.components_generated == 2

    async def test_one_missing_section_fails_the_build_and_is_named(self, tmp_path):
        result = await _build(tmp_path, _Engine(about=["", ""]))
        assert result.success is False
        assert any("about" in e and "hero" not in e for e in result.errors)
        assert (tmp_path / "index.html").exists(), "the partial page is kept for inspection"

    async def test_command_names_the_missing_section_and_exits_1(self, tmp_path, capsys):
        from orchestrator.commands.website import _report

        result = await _build(tmp_path, _Engine(about=["", ""]))
        with pytest.raises(SystemExit) as exit_info:
            _report(result, tmp_path)
        assert exit_info.value.code == 1
        assert "about" in capsys.readouterr().out


class TestInventedFacts:
    @pytest.mark.parametrize(
        "html",
        [
            "<blockquote>Best dentist ever!</blockquote>",
            "<p>Write to info@smile.example</p>",
            '<a href="tel:+302310999999">Call us</a>',
            "<p>Whitening from €120</p>",
            "<p>500+ happy patients</p>",
            "<p>98% would return</p>",
            "<p>Rated 4.9/5</p>",
        ],
    )
    def test_reports_what_the_description_does_not_say(self, html):
        assert len(invented_facts(html, _DESCRIPTION)) == 1

    @pytest.mark.parametrize(
        "html",
        [
            "<blockquote><p>Gentle and always on time.</p></blockquote>",
            '<a href="tel:+302310123456">+30 2310 123456</a>',
            "<p>Cleaning: €50</p>",
            '<style>a{width:98%}</style><script>const a="1+"</script><p>Hello</p>',
            '<input type="email" placeholder="you@example.com">',
        ],
    )
    def test_accepts_given_facts_and_code(self, html):
        assert invented_facts(html, _DESCRIPTION) == []

    async def test_asks_again_and_accepts_a_corrected_section(self, tmp_path):
        engine = _Engine(about=[_GOOD + "<p>500+ happy patients</p>", _GOOD])
        result = await _build(tmp_path, engine)
        assert "500+" in engine.prompts["about"][1]
        assert result.success is True
        assert result.quality_gate_passed is None
        assert result.total_cost == pytest.approx(
            0.04
        ), "the design and the refused answer are paid for too"

    async def test_rejects_the_build_when_the_claim_stays(self, tmp_path, capsys):
        from orchestrator.commands.website import _report

        bad = _GOOD + "<blockquote>Best dentist ever!</blockquote>"
        result = await _build(tmp_path, _Engine(about=[bad, bad]))
        assert result.success is True
        assert result.quality_gate_passed is False
        with pytest.raises(SystemExit) as exit_info:
            _report(result, tmp_path)
        assert exit_info.value.code == 2
        assert "Best dentist ever!" in capsys.readouterr().out

    async def test_prompts_forbid_invention_and_ask_for_no_testimonials(self, tmp_path):
        engine = _Engine()
        await _build(tmp_path, engine)
        assert FACTS_RULE in engine.prompts["hero"][0]
        assert FACTS_RULE in engine.prompts["brief"][0]
        assert "sample testimonials" not in engine.prompts["brief"][0]
        assert "testimonials" not in DEFAULT_SECTIONS

    async def test_page_head_invents_no_address_price_or_software(self, tmp_path):
        await _build(tmp_path, _Engine())
        html = (tmp_path / "index.html").read_text(encoding="utf-8")
        for invented in (".io", "canonical", "og:url", "SoftwareApplication", '"price"'):
            assert invented not in html

    async def test_page_head_uses_the_given_address(self, tmp_path):
        await _build(tmp_path, _Engine(), site_url="https://smile.example/")
        html = (tmp_path / "index.html").read_text(encoding="utf-8")
        assert ("link", {"rel": "canonical", "href": "https://smile.example"}) in _tags(html)

    async def test_a_quote_in_the_description_leaves_the_page_head_valid(self, tmp_path):
        description = 'Maria: "Gentle."'
        await _build(tmp_path, _Engine(), description=description)
        html = (tmp_path / "index.html").read_text(encoding="utf-8")
        block = html.split('<script type="application/ld+json">')[1].split("</script>")[0]
        assert json.loads(block)["description"] == description
        assert ("meta", {"name": "description", "content": description}) in _tags(html)

    @pytest.mark.parametrize("framework", ["html", "next.js"])
    async def test_template_fallback_invents_nothing(self, tmp_path, framework, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda *_: None)  # no npm install
        sections = ["hero", "features", "pricing", "testimonials", "faq", "cta", "footer"]
        await _build(tmp_path, None, framework=framework, sections=sections)
        text = "\n".join(
            p.read_text(encoding="utf-8")
            for p in tmp_path.rglob("*")
            if p.suffix in {".html", ".tsx", ".ts", ".txt"}
        )
        for invented in (
            "Sarah Chen", "SOC 2", "14 days", "$29", "Join thousands", "SaaS", ".io",
            "48 hours", "Free Trial", "cancel", "SoftwareApplication", "24/7",
        ):  # fmt: skip
            assert invented not in text, invented


class TestNoTraining:
    @pytest.mark.parametrize(("allow", "forbids"), [(False, True), (True, False)])
    def test_site_engine_forbids_training_unless_allowed(self, monkeypatch, allow, forbids):
        from orchestrator.generators.site_engine import build_site_engine

        monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-dummy")
        engine = build_site_engine(allow_training_on_output=allow)
        assert engine._c.policy_guard.forbids_training() is forbids

    @pytest.mark.parametrize("allow", [False, True])
    @pytest.mark.parametrize("kind", ["image", "video"])
    async def test_media_requests_refuse_data_collection(self, monkeypatch, kind, allow):
        from orchestrator.infrastructure import image_client, video_client

        module = {"image": image_client, "video": video_client}[kind]
        client_class = {"image": "ImageGenClient", "video": "VideoGenClient"}[kind]
        sent = []

        async def _post(self, url, headers=None, json=None):
            sent.append(json)
            return SimpleNamespace(status_code=400, text="no")

        monkeypatch.setattr(module.httpx.AsyncClient, "post", _post)
        client = getattr(module, client_class)(api_key="k", forbid_training=not allow)
        await client.generate("a tooth")
        assert sent
        expected = None if allow else {"data_collection": "deny"}
        assert all(payload.get("provider") == expected for payload in sent)

    @pytest.mark.parametrize("allow", [False, True])
    async def test_generator_passes_the_rule_to_both_media_clients(
        self, tmp_path, monkeypatch, allow
    ):
        from orchestrator.infrastructure import image_client, video_client

        seen = []

        class _Client:
            def __init__(self, **kwargs):
                seen.append(kwargs["forbid_training"])

            async def generate(self, **_):
                return SimpleNamespace(success=True, mime_type="", error=None)

        monkeypatch.setattr(image_client, "ImageGenClient", _Client)
        monkeypatch.setattr(video_client, "VideoGenClient", _Client)
        await _build(
            tmp_path,
            _Engine(),
            image_model="auto",
            hero_video=True,
            allow_training_on_output=allow,
        )
        assert seen == [not allow, not allow]

    def test_manifest_and_command_accept_the_new_settings(self, tmp_path):
        import argparse

        from orchestrator.commands import website
        from orchestrator.generators.website_factory import load_manifest

        manifest = tmp_path / "m.json"
        site = {"slug": "s", "description": "d", "site_url": "https://s.example"}
        manifest.write_text(json.dumps({"sites": [site]}), encoding="utf-8")
        spec = load_manifest(manifest)[0]
        assert spec.allow_training_on_output is False
        assert spec.site_url == "https://s.example"
        assert spec.sections == list(DEFAULT_SECTIONS)

        parser = argparse.ArgumentParser()
        website.register(parser.add_subparsers())
        args = parser.parse_args(["website", "-d", "x"])
        assert args.allow_training is False
        assert args.sections == ",".join(DEFAULT_SECTIONS)
