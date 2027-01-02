"""Colours, fonts and cautions that fit a kind of business, from the UI UX Pro Max data.

The tables in ``ui_ux_pro_max/`` are unchanged copies (MIT, see LICENSE.txt there and
``design/skills/SOURCE.md``). This module only finds the rows that fit a request.
"""

from __future__ import annotations

import csv
import math
import re
from collections import Counter
from collections.abc import Collection
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_DATA = Path(__file__).parent / "ui_ux_pro_max"
_COLOURS = {
    "primary": "Primary",
    "on_primary": "On Primary",
    "secondary": "Secondary",
    "accent": "Accent",
    "background": "Background",
    "surface": "Card",
    "surface_alt": "Muted",
    "text_primary": "Foreground",
    "text_secondary": "Muted Foreground",
    "border": "Border",
}
# Words that stand in many requests and say nothing about the business.
_COMMON = frozenset(
    [
        "a",
        "an",
        "and",
        "app",
        "application",
        "are",
        "as",
        "at",
        "build",
        "by",
        "clean",
        "create",
        "design",
        "for",
        "from",
        "has",
        "have",
        "home",
        "html",
        "css",
        "in",
        "is",
        "it",
        "its",
        "javascript",
        "js",
        "landing",
        "make",
        "modern",
        "need",
        "of",
        "on",
        "one",
        "online",
        "or",
        "our",
        "page",
        "pages",
        "plain",
        "platform",
        "product",
        "service",
        "services",
        "simple",
        "site",
        "sites",
        "small",
        "that",
        "the",
        "their",
        "them",
        "this",
        "to",
        "tool",
        "we",
        "web",
        "website",
        "websites",
        "with",
        "you",
        "your",
    ]
)


@dataclass(frozen=True)
class ProductDesign:
    """What the tables advise for one kind of business."""

    kind: str
    style: str
    colors: dict[str, str]
    heading_font: str
    body_font: str
    font_kinds: tuple[str, str]
    avoid: str


def _words(text: str) -> set[str]:
    words = (word.removesuffix("s") for word in re.findall(r"[a-z]{2,}", text.lower()))
    return {word for word in words if word not in _COMMON}


@lru_cache(maxsize=1)
def _tables() -> dict[str, list[dict[str, str]]]:
    tables = {}
    for name in ("products", "colors", "typography", "ui-reasoning"):
        with open(_DATA / f"{name}.csv", encoding="utf-8-sig", newline="") as file:
            tables[name] = list(csv.DictReader(file))
    return tables


def _ranked(wanted: Collection[str], rows: list[set[str]]) -> list[tuple[float, int]]:
    """Row numbers by how many rare words they share with *wanted*, best first."""
    seen = Counter(word for row in rows for word in row)
    # "barbershop" also asks for "barber".
    asked = {w for w in seen if w in wanted or len(w) > 4 and any(x.startswith(w) for x in wanted)}
    scores = [
        (sum(math.log(len(rows) / seen[w]) for w in row & asked), i) for i, row in enumerate(rows)
    ]
    return sorted((s for s in scores if s[0] > 0), key=lambda s: (-s[0], s[1]))


def _font_kinds(category: str) -> tuple[str, str]:
    """CSS generic families for a category such as "Serif + Sans"."""
    parts = category.lower().split(" + ")
    kinds = []
    for part in (parts[0], parts[1] if len(parts) > 1 else parts[0]):
        if "mono" in part:
            kinds.append("monospace")
        else:
            kinds.append("serif" if "serif" in part else "sans-serif")
    return kinds[0], kinds[1]


def product_designs(request: str, count: int = 3) -> list[ProductDesign]:
    """Return the advice for the kinds of business that fit *request*, best first."""
    tables = _tables()
    products = [_words(f"{r['Product Type']} {r['Keywords']}") for r in tables["products"]]
    # The pairs for phone apps are made for another kind of screen.
    pairs = [r for r in tables["typography"] if "mobile" not in r["Best For"].lower()]
    fonts = [_words(f"{r['Best For']} {r['Mood/Style Keywords']}") for r in pairs]
    colours = {r["Product Type"]: r for r in tables["colors"]}
    reasons = {r["UI_Category"]: r for r in tables["ui-reasoning"]}
    found = []
    for _, i in _ranked(_words(request), products)[:count]:
        kind = tables["products"][i]["Product Type"]
        mood = _words(reasons[kind]["Typography_Mood"])
        best = _ranked(products[i] | mood, fonts)
        pair = pairs[best[0][1] if best else 0]
        found.append(
            ProductDesign(
                kind=kind,
                style=reasons[kind]["Style_Priority"],
                colors={ours: colours[kind][theirs] for ours, theirs in _COLOURS.items()},
                heading_font=pair["Heading Font"],
                body_font=pair["Body Font"],
                font_kinds=_font_kinds(pair["Category"]),
                avoid=reasons[kind]["Anti_Patterns"],
            )
        )
    return found


def design_advice(request: str, count: int = 3) -> str:
    """The same as text for a prompt, or "" when no kind of business fits."""
    return "\n".join(
        f"- {d.kind}: style {d.style}; fonts {d.heading_font} and {d.body_font}; "
        f"avoid {d.avoid}; colours " + ", ".join(f"{k} {v}" for k, v in d.colors.items())
        for d in product_designs(request, count)
    )
