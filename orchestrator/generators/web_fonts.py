"""Put a site's fonts beside its pages, so that a visitor's browser asks no other website."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

_CSS = "https://fonts.googleapis.com/css2"
_FILES = "https://fonts.gstatic.com/"
# Google sends one small WOFF2 file per alphabet only to browsers that it knows.
_BROWSER = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/130.0.0.0 Safari/537.36"
)
# A font without one of the weights is refused as a whole, so fewer are asked for next.
_WEIGHTS = (
    ":wght@400;500;600;700;800;900",
    ":wght@400;500;600;700;800",
    ":wght@400;500;600;700",
    ":wght@400;700",
    "",
)
_ALPHABETS = frozenset({"latin", "latin-ext", "greek", "greek-ext", "cyrillic"})
_FACE = re.compile(r"/\*\s*([\w-]+)\s*\*/\s*(@font-face\s*{[^}]*})")
_ADDRESS = re.compile(r"url\((https://[^)]+)\)")
_FAMILY_WEIGHT = re.compile(r"font-family:\s*['\"]([^'\"]+)['\"][^}]*?font-weight:\s*(\d+)")
# Every computer has these or a close relative. There is nothing to fetch.
SYSTEM_FONTS = frozenset(
    {"arial", "courier", "courier new", "georgia", "helvetica", "system-ui", "times new roman"}
)


async def _faces(client: httpx.AsyncClient, family: str) -> str:
    for weights in _WEIGHTS:
        query = f"family={family.replace(' ', '+')}{weights}&display=swap"
        answer = await client.get(f"{_CSS}?{query}")
        if answer.status_code == 200:
            return answer.text
    return ""


async def _save(client: httpx.AsyncClient, family: str, folder: Path) -> str:
    """Save one family to *folder* and return its CSS."""
    slug = re.sub(r"[^a-z0-9]+", "-", family.lower())
    saved: dict[str, str] = {}
    css = []
    for alphabet, face in _FACE.findall(await _faces(client, family)):
        address = _ADDRESS.search(face)
        if alphabet not in _ALPHABETS or address is None or not address[1].startswith(_FILES):
            continue
        # A variable font is one file for all its weights.
        if address[1] not in saved:
            data = (await client.get(address[1])).raise_for_status().content
            name = f"{slug}-{alphabet}-{len(saved)}.woff2"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / name).write_bytes(data)
            saved[address[1]] = name
        css.append(face.replace(address[1], f"{folder.name}/{saved[address[1]]}"))
    return "\n".join(css)


def loaded_weights(css: str) -> dict[str, list[str]]:
    """The weights of each family that *css* loads. Any other weight is drawn by the browser."""
    weights: dict[str, set[str]] = {}
    for family, weight in _FAMILY_WEIGHT.findall(css):
        weights.setdefault(family, set()).add(weight)
    return {family: sorted(found) for family, found in weights.items()}


async def save_fonts(families: Iterable[str], site: Path) -> str:
    """Save *families* to ``fonts/`` of *site* and return the CSS that loads them.

    A font that cannot be had is left out: the page then shows the next one of its list.
    """
    css = []
    async with httpx.AsyncClient(timeout=20, headers={"User-Agent": _BROWSER}) as client:
        for family in dict.fromkeys(families):
            if family.lower() in SYSTEM_FONTS:
                continue
            try:
                faces = await _save(client, family, site / "fonts")
            except (httpx.HTTPError, OSError) as exc:
                logger.warning("The font %s could not be fetched: %s", family, exc)
                continue
            if faces:
                css.append(faces)
            else:
                logger.warning("The font %s is not on Google Fonts", family)
    return "\n".join(css)
