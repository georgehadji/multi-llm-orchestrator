"""One design for a whole site, chosen before its sections are written.

Every section is a separate model answer. Without a common decision each writer picks its own
look, or all of them fall back to the same one. The choice follows the bundled design skills:
frontend-design gives the directions, UI UX Pro Max the colours and fonts of the trade, and
taste-skill and impeccable say what to refuse (``design/skills/SOURCE.md``).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ..design.catalogs.product_design import design_advice, product_designs
from ..design.taste_skill_loader import get_default_loader
from ..design_system import ColorTokens, DesignSystem
from ..models import Task, TaskType
from .website_palette import contrast_ratio, readable_on

logger = logging.getLogger(__name__)

# The one column that all sections share. Each section is written alone, so each would choose
# its own width. ``!important`` keeps a section's own class on the same element from moving it.
GRID_CLASS = "site-width"
GRID_CSS = f"""\
:root {{ --page-width: 1200px; --page-gutter: clamp(1.25rem, 4vw, 3rem); }}
.{GRID_CLASS} {{
  width: min(100% - 2 * var(--page-gutter), var(--page-width)) !important;
  max-width: none !important;
  margin-inline: auto !important;
  padding-inline: 0 !important;
}}
.{GRID_CLASS} .{GRID_CLASS} {{ width: 100% !important; }}
:not(.{GRID_CLASS}):has(> .{GRID_CLASS}) {{
  max-width: none !important;
  margin-inline: 0 !important;
  padding-inline: 0 !important;
}}"""
GRID_RULE = (
    f'Put the content of the section in <div class="{GRID_CLASS}">, directly inside the section, '
    "and the content of a <header> with the menu in one of its own. styles.css gives this class "
    "the column that all sections share: set no width, side margin or side padding on it. "
    "Backgrounds that fill the window go on the element around it; narrower text goes inside it."
)

TYPE_RULE = (
    "Headings: styles.css gives h1 to h4 one weight, var(--weight-heading), and every h2 one size, "
    "var(--text-heading). Do not set these again. Only the first section of the page has an h1, in "
    "var(--text-display). Keep h3 and h4 smaller than an h2, and all other text except a single "
    "planned showpiece too. Keep a time, a price or a phone number on one line with "
    "white-space: nowrap. Leave figures in their normal width: tabular-nums pulls the colon of "
    "10:00 apart in many fonts."
)

_COLOURS = (
    "primary",
    "on_primary",
    "secondary",
    "accent",
    "background",
    "surface",
    "surface_alt",
    "text_primary",
    "text_secondary",
    "border",
)
_KINDS = ("serif", "sans-serif", "monospace", "cursive")
_FAMILY = re.compile(r"[A-Za-z0-9][A-Za-z0-9 ]{1,40}")
_HEX = re.compile(r"#[0-9a-fA-F]{6}")
_MAX_TEXT = 400


@dataclass
class SiteDesign:
    """What every section of a site shares."""

    direction: str = ""
    signature: str = ""
    shape: str = ""
    motion: str = ""
    picture: str = ""  # What the made pictures show
    colors: dict[str, str] = field(default_factory=dict)
    heading_font: str = ""
    body_font: str = ""
    font_kinds: tuple[str, str] = ("sans-serif", "sans-serif")
    heading_weight: int = 700
    layouts: dict[str, str] = field(default_factory=dict)
    cost_usd: float = 0.0

    def apply(self, design_system: DesignSystem) -> None:
        """Put the colours and fonts into *design_system*."""
        for name, value in self.colors.items():
            setattr(design_system.colors, name, value)
        if "text_primary" in self.colors:
            design_system.colors.text = self.colors["text_primary"]
        if self.heading_font and self.body_font:
            design_system.font_heading = self.heading_font
            design_system.font_body = self.body_font
            design_system.font_kinds = self.font_kinds
            design_system.typography.font_sans = f"'{self.body_font}', {self.font_kinds[1]}"

    def for_section(self, section: str) -> str:
        """What the writer of *section* must know."""
        layout = self.layouts.get(section, "")
        lines = [
            ("Direction", self.direction),
            ("The one memorable move of the site", self.signature),
            ("Corners, buttons and borders", self.shape),
            ("Motion", self.motion),
            ("What the pictures show", self.picture),
            ("Layout of this section", layout),
        ]
        said = "\n".join(f"{name}: {text}" for name, text in lines if text)
        if not said:
            return ""
        return f"DESIGN OF THIS SITE (the same for every section, do not mix in another):\n{said}"


def type_css(weight: int) -> str:
    """One weight for all headings and one size for the headings of sections."""
    return f"""\
:root {{
  --weight-heading: {weight};
  --text-display: clamp(2.75rem, 7vw, 6rem);
  --text-heading: clamp(1.75rem, 3.5vw, 3rem);
}}
h1, h2, h3, h4 {{ font-weight: var(--weight-heading) !important; }}
h2 {{ font-size: var(--text-heading) !important; }}"""


def nearest_weight(wanted: int, loaded: Sequence[str]) -> int:
    """The loaded weight next to *wanted*, or *wanted* when the font is not loaded here."""
    return min((int(w) for w in loaded), key=lambda w: abs(w - wanted), default=wanted)


def is_open(design_system: DesignSystem) -> bool:
    """True when nobody has given colours or fonts, so that they can be chosen here."""
    default = DesignSystem()
    return (
        design_system.colors == ColorTokens()
        and design_system.typography == default.typography
        and design_system.font_heading == default.font_heading
        and design_system.font_body == default.font_body
    )


def _text(value: Any) -> str:
    return " ".join(str(value).split())[:_MAX_TEXT] if isinstance(value, (str, int, float)) else ""


def _readable(colors: dict[str, str]) -> dict[str, str]:
    """Move colours that cannot be read on the page until they can."""
    page = colors["background"]
    colors["text_primary"] = readable_on(colors["text_primary"], page, 7.0)
    colors["text_secondary"] = readable_on(colors["text_secondary"], page, 4.5)
    if contrast_ratio(colors["on_primary"], colors["primary"]) < 4.5:
        poles = ("#ffffff", "#111111")
        colors["on_primary"] = max(poles, key=lambda p: contrast_ratio(p, colors["primary"]))
    return colors


def from_catalog(request: str) -> SiteDesign:
    """The design that the tables give for the trade, without a model."""
    best = product_designs(request, count=1)
    if not best:
        return SiteDesign()
    return SiteDesign(
        colors=_readable(dict(best[0].colors)),
        heading_font=best[0].heading_font,
        body_font=best[0].body_font,
        font_kinds=best[0].font_kinds,
    )


def read_answer(answer: str, sections: Sequence[str], start: SiteDesign) -> SiteDesign:
    """Turn the model's JSON into a design. What is missing or unusable comes from *start*."""
    found = re.search(r"{.*}", answer, re.S)
    data = json.loads(found.group(0) if found else answer)
    if not isinstance(data, dict):
        raise ValueError("the design is not a JSON object")

    given = data.get("colors")
    given = given if isinstance(given, dict) else {}
    colors = {n: given[n] for n in _COLOURS if _HEX.fullmatch(str(given.get(n, "")))}
    # Half of one palette does not go with half of another.
    colors = _readable(colors) if len(colors) == len(_COLOURS) else dict(start.colors)

    fonts = [data.get("heading_font"), data.get("body_font")]
    fonts = [f if isinstance(f, dict) else {} for f in fonts]
    names = [str(f.get("family", "")).strip() for f in fonts]
    kinds = [str(f.get("kind", "")) for f in fonts]
    if all(_FAMILY.fullmatch(n) for n in names) and all(k in _KINDS for k in kinds):
        heading, body, font_kinds = names[0], names[1], (kinds[0], kinds[1])
    else:
        heading, body, font_kinds = start.heading_font, start.body_font, start.font_kinds

    weight = data.get("heading_weight")
    layouts = data.get("sections")
    layouts = layouts if isinstance(layouts, dict) else {}
    return SiteDesign(
        direction=_text(data.get("direction", "")),
        signature=_text(data.get("signature", "")),
        shape=_text(data.get("shape", "")),
        motion=_text(data.get("motion", "")),
        picture=_text(data.get("picture", "")),
        colors=colors,
        heading_font=heading,
        body_font=body,
        font_kinds=font_kinds,
        heading_weight=weight if weight in range(300, 901, 100) else start.heading_weight,
        layouts={s: _text(layouts[s]) for s in sections if s in layouts},
    )


def _prompt(
    request: str, style: str, sections: Sequence[str], framework: str, pictures: Sequence[str]
) -> str:
    picture_rule = (
        "An image model can make one picture for each of these sections: "
        f"{', '.join(pictures)}. Plan a picture in at least one of them, unless the request wants "
        "none, and say in its layout where it sits and how large it is. A picture shows material, "
        "tools, light or a place that suits the trade: no text, no faces, and nothing that passes "
        "for the real rooms, staff or work of this business."
        if pictures
        else "There are no pictures. Plan none."
    )
    advice = design_advice(request) or "- No kind of business in the data fits. Decide yourself."
    return f"""Choose the visual design of one {framework} website. Write no code: later, other
writers build one section each, and your answer is all that keeps their work together.

<request>
{request}
</request>
Wanted tone: {style}
Sections, in order: {", ".join(sections)}

<directions source="frontend-design skill">
{get_default_loader().load("frontend_design")}
</directions>

<trade_data source="UI UX Pro Max skill">
{advice}
</trade_data>

How to decide:
1. What the request says about colours, fonts, style or an existing brand comes first.
2. Take one direction and keep to it. Surprise only as far as visitors of this business would
   still trust it: a clinic or a law firm must look reliable and be easy to read.
3. The trade data is a starting point, not a must. Its colours may be changed to fit the direction.
4. Choose fonts that are free on Google Fonts and have the letters of the site's language.
   Replace a commercial font with a free one of the same character. At most two families.
5. Give each section its own layout, so that neighbours differ. No row of equal icon cards, no
   small label above headings, no gradient text, no numbers such as 01 and 02.
6. The signature is one thing that plain HTML and CSS can show and that suits this business only.
7. styles.css puts every section in one centred column of at most 1200px, so its left edge is the
   same everywhere. Plan full-width backgrounds if you like, but no section with other margins.
8. {picture_rule}
9. Plan no quotes, figures, people or features that the request does not give.

Return only a JSON object:
{{"direction": "its name and, in one sentence, why it fits",
 "signature": "one sentence",
 "shape": "corner radius in px, button style and borders, one sentence",
 "motion": "what moves and how, one sentence",
 "picture": "what the pictures show and in which style, one sentence, or empty",
 "colors": {{{", ".join(f'"{name}": "#rrggbb"' for name in _COLOURS)}}},
 "heading_font": {{"family": "...", "kind": "one of {", ".join(_KINDS)}"}},
 "body_font": {{"family": "...", "kind": "..."}},
 "heading_weight": 700,
 "sections": {{"<section name>": "its layout on a desktop and on a phone, one or two sentences"}}}}"""


async def choose_design(
    engine: Any,
    request: str,
    style: str,
    sections: Sequence[str],
    framework: str,
    pictures: Sequence[str] = (),
) -> SiteDesign:
    """Choose the design for a site. Falls back to the tables when no model can answer."""
    start = from_catalog(request)
    if engine is None:
        return start
    cost = 0.0
    try:
        result = await engine._execute_task(
            Task(
                id="website_design_000",
                type=TaskType.CODE_GEN,
                prompt=_prompt(request, style, sections, framework, pictures),
                max_output_tokens=4096,
                acceptance_threshold=0.7,
                max_iterations=1,
            )
        )
        cost = getattr(result, "cost_usd", 0) or 0.0
        design = read_answer(result.output, sections, start)
    except Exception as exc:  # noqa: BLE001 - a site without this step is still a site
        logger.warning("No design from a model, using the tables: %s", exc)
        design = start
    design.cost_usd = cost
    return design


_HEADER = re.compile(r"<header\b.*?</header\s*>", re.S | re.I)
_ON_GRID = re.compile(rf"""\bclass\s*=\s*["'][^"']*(?<![\w-]){GRID_CLASS}(?![\w-])""", re.I)
_BACKGROUND_CLIP = re.compile(r"background-clip\s*:\s*text", re.I)
_SIDE_BAR = re.compile(r"border-(?:left|inline-start)\s*:\s*(?:[3-9]|\d\d)px\s+solid", re.I)
_PICTOGRAPH = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf]")
_OTHER_FONT = re.compile(
    r"fonts\.(?:googleapis|gstatic)\.com|@font-face|"
    r"font-family\s*:\s*(?!\s*(?:var\(|inherit|[^;}]*monospace))[^;}]+",
    re.I,
)
_SHOWN = re.compile(r"<(script|style)\b.*?</\1\s*>|<[^>]+>", re.S | re.I)


_TABULAR = re.compile(r"\s*\btabular-nums\b")
_TNUM = re.compile(r"""(["']tnum["'])(?:\s+(?:1|on)\b)?(?!\s*(?:0|off))""")
_TIMES = re.compile(r"(\d{1,2}[:.]\d{2})(\s*)([-\u2013\u2014]|to)(\s*)(?=\d{1,2}[:.]\d{2})")
_CODE_OR_TAG = re.compile(r"(<(?:script|style)\b.*?</(?:script|style)\s*>|<[^>]+>)", re.S | re.I)


def set_times(html: str) -> str:
    """Show times as they are written: no gaps around the colon, and a span of hours on one line."""
    html = _TNUM.sub(r"\1 0", _TABULAR.sub("", html))
    joined = [
        # Odd parts are tags and code, in which nothing is shown.
        part if i % 2 else _TIMES.sub(_join_times, part)
        for i, part in enumerate(_CODE_OR_TAG.split(html))
    ]
    return "".join(joined)


def _join_times(span: re.Match[str]) -> str:
    start, before, dash, after = span.groups()
    return (
        f"{start}{chr(0xA0) if before else chr(0x2060)}{dash}{chr(0xA0) if after else chr(0x2060)}"
    )


def refused(html: str) -> list[str]:
    """Habits in a section that the design skills refuse and that can be told from its code."""
    faults = []
    menus = [h for h in _HEADER.findall(html) if re.search(r"<nav\b", h, re.I)]
    rest = html
    for menu in menus:
        rest = rest.replace(menu, "")
    parts = [part for part in (*menus, rest) if _SHOWN.sub(" ", part).strip()]
    if not all(_ON_GRID.search(part) for part in parts):
        faults.append(f"content outside the shared column. {GRID_RULE}")
    if _BACKGROUND_CLIP.search(html):
        faults.append("text filled with a gradient. Use weight or size instead")
    if _SIDE_BAR.search(html):
        faults.append("a thick coloured bar down one side of a box. Use a full border or a tint")
    if _PICTOGRAPH.search(_SHOWN.sub(" ", html)):
        faults.append("emoji or symbol characters as icons. Draw inline SVG or leave them out")
    if _OTHER_FONT.search(html):
        faults.append(
            "a font of its own. Use only var(--font-heading) and var(--font-body), which are loaded"
        )
    return faults
