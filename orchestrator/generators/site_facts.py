"""
What a generated website may state about a business, and a check that it did.

Only the person who ordered the site knows its customers, prices and contact
details. The prompts carry ``FACTS_RULE``; ``invented_facts`` then reads the
answer, because a model can ignore a prompt. The check covers claims that can be
compared with the given text: quotes, e-mail addresses, phone links, prices,
percentages, "500+" counts and "4.9/5" ratings. It cannot judge free prose.
"""

from __future__ import annotations

import html as html_lib
import re

# No "testimonials": a default page has no real ones to show.
DEFAULT_SECTIONS: tuple[str, ...] = ("hero", "features", "pricing", "faq", "cta", "footer")

FACTS_RULE = (
    "FACTS: State only facts found in the project description or the content extracted from "
    "the source URL. Never invent testimonials, quotes, reviews, ratings, customers, client "
    "logos, projects, team members, founding stories, statistics, prices, free trials, "
    "guarantees, awards, certifications, integrations, addresses, opening hours, phone "
    "numbers, e-mail addresses or social media profiles. Where such a fact is missing, leave "
    "it out and write about what is known, or invite the visitor to ask. Do not write "
    "placeholders such as 'Lorem ipsum' or '[name]'."
)

_HIDDEN = re.compile(r"<(script|style)\b.*?</\1\s*>|<!--.*?-->", re.DOTALL | re.IGNORECASE)
_QUOTE = re.compile(r"<(blockquote|q)\b[^>]*>(.*?)</\1\s*>", re.DOTALL | re.IGNORECASE)
_TEL = re.compile(r"""href\s*=\s*["']tel:([^"']+)""", re.IGNORECASE)
_MAILTO = re.compile(r"""href\s*=\s*["']mailto:([^"'?]+)""", re.IGNORECASE)
_DATA_TEL = re.compile(r'"telephone"\s*:\s*"([^"]+)"', re.IGNORECASE)  # JSON-LD
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]*\w")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_CLAIM = re.compile(
    r"[$€£]\s?\d+(?:[.,]\d+)*"  # $29
    r"|\d+(?:[.,]\d+)*\s?(?:[$€£]|EUR\b|USD\b|GBP\b)"  # 29 €
    r"|\d+(?:[.,]\d+)*\s?[%+]"  # 98%, 500+
    r"|\d(?:[.,]\d)?\s?/\s?5\b"  # 4.9/5
)
_PHONE_DIGITS = 8  # compares local and international spellings of one number


def _text(markup: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", " ", markup))


def _letters(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def gives_contact(text: str) -> bool:
    """True when *text* holds an e-mail address or a phone number to put on the site."""
    return bool(_EMAIL.search(text) or re.search(r"\+?\d(?:[\s().-]{0,2}\d){8,}", text))


def invented_facts(markup: str, known: str) -> list[str]:
    """Claims in *markup* (HTML) that the text in *known* does not support."""
    visible = _HIDDEN.sub(" ", markup)
    text = _text(visible)
    found: list[str] = []

    for match in _QUOTE.finditer(visible):
        quote = " ".join(_text(match.group(2)).split())
        if quote and _letters(quote) not in _letters(known):
            found.append(f'quote "{quote[:120]}"')

    for email in _MAILTO.findall(visible) + _EMAIL.findall(text):
        if email.strip().lower() not in known.lower():
            found.append(f"e-mail address {email.strip()}")

    known_digits = re.sub(r"\D", "", known)
    for phone in _TEL.findall(visible) + _DATA_TEL.findall(markup):
        if re.sub(r"\D", "", phone)[-_PHONE_DIGITS:] not in known_digits:
            found.append(f"phone number {phone}")

    known_numbers = set(_NUMBER.findall(known))
    for claim in _CLAIM.findall(text):
        if _NUMBER.findall(claim)[0] not in known_numbers:
            found.append(f"figure {claim.strip()}")

    return list(dict.fromkeys(found))
