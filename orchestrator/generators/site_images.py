"""
Pictures of a generated site: how colours are described, and sizes that must be exact.
"""

from __future__ import annotations

import colorsys
import re
from pathlib import Path

# What a link preview and a phone's home screen ask for.
EXACT_SIZES = {"og-image": (1200, 630), "apple-touch-icon": (180, 180)}

_HUES = (
    (15, "red"),
    (45, "orange"),
    (70, "yellow"),
    (165, "green"),
    (200, "turquoise"),
    (255, "blue"),
    (290, "purple"),
    (340, "pink"),
    (360, "red"),
)


def color_word(color: str) -> str:
    """A word for a hex colour: image models paint "#0002fa" into the picture as text."""
    match = re.fullmatch(r"#([0-9a-fA-F]{6})", color.strip())
    if not match:
        return "neutral"
    red, green, blue = (int(match.group(1)[i : i + 2], 16) / 255 for i in (0, 2, 4))
    hue, light, saturation = colorsys.rgb_to_hls(red, green, blue)
    if light < 0.1:
        return "black"
    if light > 0.93:
        return "white"
    shade = "dark " if light < 0.35 else "light " if light > 0.7 else ""
    if saturation < 0.15:
        return f"{shade}grey"
    return shade + next(name for limit, name in _HUES if hue * 360 <= limit)


def fit_exact_sizes(img_dir: Path, page_picture: str = "") -> None:
    """Cut the preview and the phone icon to size; models answer in sizes of their own.

    The preview is made from *page_picture* when the page shows one, so that a shared
    link shows what the page shows. Needs Pillow; without it the files stay as they are.
    """
    try:
        from PIL import Image, ImageOps
    except ImportError:
        return

    def find(name: str) -> Path | None:
        files = (img_dir / f"{name}{ext}" for ext in (".png", ".webp", ".jpg"))
        return next((f for f in files if f.exists()), None)

    for name, size in EXACT_SIZES.items():
        source = find(page_picture if page_picture and name == "og-image" else name)
        if source is None:
            continue
        try:
            with Image.open(source) as picture:
                fitted = ImageOps.fit(picture.convert("RGB"), size)
        except OSError:  # not a picture that Pillow can read
            continue
        # Not WebP: not every app that shows a preview or a phone icon reads it.
        suffix = ".png" if name == "apple-touch-icon" else ".jpg"
        fitted.save(img_dir / f"{name}{suffix}", quality=85)
        for old in (".png", ".webp", ".jpg"):
            if old != suffix:
                (img_dir / f"{name}{old}").unlink(missing_ok=True)
