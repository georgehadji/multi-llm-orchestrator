"""Pictures of the fourth paid website build: garbled preview, icon of the wrong shape."""

from __future__ import annotations

import pytest

from orchestrator.design_system import DesignSystem
from orchestrator.generators.site_images import color_word, fit_exact_sizes
from orchestrator.generators.website_generator import WebsiteConfig, WebsiteGenerator
from orchestrator.generators.website_validator import WebsiteQualityValidator

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("color", "word"),
    [
        ("#002fa7", "dark blue"),
        ("#e4002b", "red"),
        ("#ffffff", "white"),
        ("#0b0d12", "black"),
        ("#888888", "grey"),
        ("var(--x)", "neutral"),
    ],
)
def test_colours_are_described_in_words(color, word):
    assert color_word(color) == word


def test_preview_and_icon_get_their_exact_size(tmp_path):
    image = pytest.importorskip("PIL.Image")
    image.new("RGB", (1024, 768), "blue").save(tmp_path / "hero-bg.png")
    image.new("RGB", (1024, 768), "red").save(tmp_path / "apple-touch-icon.png")
    fit_exact_sizes(tmp_path, "hero-bg")
    with image.open(tmp_path / "og-image.jpg") as preview:
        assert preview.size == (1200, 630)
    with image.open(tmp_path / "apple-touch-icon.png") as icon:
        assert icon.size == (180, 180)


async def test_each_picture_is_made_by_the_model_chosen_for_it_without_hex_codes(tmp_path):
    asked = {}

    class _Images:
        async def generate(self, prompt, model, output_path, **_):
            asked[output_path.stem] = (model, prompt)

    (tmp_path / "components").mkdir()
    (tmp_path / "components/hero.html").write_text('<img src="public/images/hero-bg.webp">')
    config = WebsiteConfig(framework="html", sections=["hero"], image_model="auto")
    generator = WebsiteGenerator()
    await generator._generate_images_llm(tmp_path, config, DesignSystem(), _Images())
    models = generator._IMAGE_MODEL_MAP
    assert asked["hero-bg"][0] == models["hero-bg"][0]
    assert "#" not in asked["hero-bg"][1] + asked["apple-touch-icon"][1]
    assert "vector" not in asked["apple-touch-icon"][0]


async def test_the_not_found_page_is_not_a_second_heading(tmp_path):
    page = "<html lang='en'><body><main><h1>x</h1></main></body></html>"
    for name in ("index.html", "404.html"):
        (tmp_path / name).write_text(page)
    check = await WebsiteQualityValidator()._check_accessibility(tmp_path)
    assert "exactly one <h1>" not in check.details
