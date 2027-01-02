"""
Making separately written HTML sections work as one static page.

Each section is its own model answer, so nobody but this module sees that two of
them use one id, that a link points at nothing, or that a form posts to a server
which a plain HTML site does not have.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from html import escape
from pathlib import Path
from urllib.parse import urlparse

_CODE_OR_COMMENT = re.compile(
    r"(<(script|style)\b.*?</\2\s*>)|<!--.*?-->", re.DOTALL | re.IGNORECASE
)
_FORM = re.compile(r"<form\b[^>]*>", re.IGNORECASE)
_WORKING_ACTION = re.compile(r"""\baction\s*=\s*["'](?:mailto:|https?://)""", re.IGNORECASE)
_ID = re.compile(r"""\bid=["']([A-Za-z][\w-]*)["']""")
_ID_REFERENCES = r"\b(?:for|form|list|headers|aria-[a-z]+)"
_IMAGE = re.compile(r"(?:\.?/)?public/images/([\w-]+)\.\w+")
_NO_IMAGE = "missing-image:"


def strip_comments(html: str) -> str:
    """Remove HTML comments, which every visitor can read, and leave scripts and styles."""
    return _CODE_OR_COMMENT.sub(lambda m: m.group(1) or "", html)


def looks_cut_off(html: str) -> bool:
    """True when an HTML answer stops in the middle."""
    low = html.lower()
    return not low.rstrip().endswith(">") or any(
        len(re.findall(rf"<{tag}\b", low)) > low.count(f"</{tag}")
        for tag in ("section", "style", "script")
    )


def needs_server(html: str) -> list[str]:
    """Parts of *html* that cannot work on a site without a server."""
    faults = [
        "a form that no server receives"
        for form in _FORM.findall(html)
        if not _WORKING_ACTION.search(form)
    ]
    if re.search(r"""["'`]/api/""", html):
        faults.append("a request to /api/, which does not exist")
    return list(dict.fromkeys(faults))


def rename_id(html: str, old: str, new: str, *, links: bool = True) -> str:
    """Rename an id wherever one section uses it; ``links=False`` leaves ``href="#old"``."""
    esc = re.escape(old)
    html = re.sub(rf"""(\bid=["']){esc}(["'])""", rf"\g<1>{new}\g<2>", html)
    before = "" if links else r"""(?<!href=["'])"""
    html = re.sub(rf"{before}#{esc}(?![\w-])", f"#{new}", html)
    html = re.sub(rf"""(getElementById\(\s*["']){esc}(["']\s*\))""", rf"\g<1>{new}\g<2>", html)
    return re.sub(
        rf"""({_ID_REFERENCES}=["'])([^"']*)""",
        lambda m: m.group(1) + " ".join(new if i == old else i for i in m.group(2).split(" ")),
        html,
    )


def namespace_ids(components: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Give ids that several sections share a section prefix, so each keeps its own.

    A section's own name is the address other sections link to. It stays with that
    section, and links to it are left alone everywhere.
    """
    names = {stem for stem, _ in components}
    ids = [set(_ID.findall(html)) for _, html in components]
    shared = {i for own in ids for i in own if sum(i in other for other in ids) > 1}
    out: list[tuple[str, str]] = []
    for (stem, html), own in zip(components, ids):
        # Longest first: a short id must not rewrite a longer one that starts with it.
        for el_id in sorted(own, key=len, reverse=True):
            if el_id != stem and (el_id in shared or el_id in names):
                html = rename_id(html, el_id, f"{stem}-{el_id}", links=el_id not in names)
        out.append((stem, html))
    return out


def image_names(html: str) -> set[str]:
    """Names, without extension, of the site's own images that *html* uses."""
    return set(_IMAGE.findall(html))


def resolve_images(text: str, find: Callable[[str], str | None]) -> str:
    """Point image references at the files that were made, and drop those that were not."""
    text = _IMAGE.sub(lambda m: find(m.group(1)) or f"{_NO_IMAGE}{m.group(1)}", text)
    text = re.sub(rf"<img\b[^>]*{_NO_IMAGE}[^>]*>", "", text, flags=re.IGNORECASE)
    return re.sub(rf"""url\(\s*["']?{_NO_IMAGE}[\w-]+["']?\s*\)""", "none", text)


def add_main_landmark(sections: list[tuple[str, str]]) -> list[str]:
    """Put the sections in one <main>, so that screen readers can jump to the content.

    A header section before them and a footer after them stay outside.
    """
    parts = [html for _, html in sections]
    if not parts or any(re.search(r"<main\b", html, re.IGNORECASE) for html in parts):
        return parts
    outside = ["header" in stem or "nav" in stem or "footer" in stem for stem, _ in sections]
    if all(outside):
        return parts
    first = outside.index(False)
    last = len(outside) - outside[::-1].index(False)
    return [*parts[:first], "  <main>", *parts[first:last], "  </main>", *parts[last:]]


def write_discovery_files(output_dir: Path, site_url: str) -> None:
    """robots.txt and sitemap.xml for a one-page site at *site_url*."""
    (output_dir / "robots.txt").write_text(
        f"User-agent: *\nAllow: /\nSitemap: {site_url}/sitemap.xml\n", encoding="utf-8"
    )
    (output_dir / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        f"  <url><loc>{escape(site_url)}/</loc></url>\n"
        "</urlset>\n",
        encoding="utf-8",
    )


def page_description(text: str, limit: int = 160) -> str:
    """The start of *text* for search results: whole sentences if one fits, else whole words."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    sentences = re.match(rf".{{1,{limit - 1}}}[.!?](?=\s)", text)
    if sentences:
        return sentences.group(0)
    return text[: limit - 1].rsplit(" ", 1)[0] + "…"


def load_first_image_early(parts: list[str]) -> list[str]:
    """Drop loading="lazy" from the page's first image: visitors wait for that one."""
    for i, html in enumerate(parts):
        image = re.search(r"<img\b[^>]*>", html, re.IGNORECASE)
        if image:
            eager = re.sub(r"""\s+loading=["']lazy["']""", "", image.group(0), flags=re.IGNORECASE)
            return [*parts[:i], html.replace(image.group(0), eager, 1), *parts[i + 1 :]]
    return parts


def write_not_found_page(
    output_dir: Path, name: str, site_url: str, page: str, icons: list[str]
) -> None:
    """A 404.html that leads back to the site and repeats its contact links."""
    base = urlparse(site_url).path.rstrip("/")  # it is served at any address, so no relative links
    contacts = []
    for scheme in ("tel", "mailto"):
        link = re.search(rf"""<a\b[^>]*href=["']({scheme}:[^"']+)["'][^>]*>(.*?)</a>""", page, re.S)
        if link:
            label = re.sub(r"<[^>]+>", "", link.group(2)).strip()
            contacts.append(f'    <p><a href="{link.group(1)}">{label}</a></p>\n')
    icon_links = "\n".join(icons).replace('href="public/', f'href="{base}/public/')
    title = f"Page not found — {escape(name)}"
    (output_dir / "404.html").write_text(
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="UTF-8">\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0">\n'
        '  <meta name="robots" content="noindex, follow">\n'
        f"  <title>{title}</title>\n"
        '  <meta name="description" content="This page could not be found.">\n'
        f'  <link rel="stylesheet" href="{base}/styles.css">\n'
        f"{icon_links}\n"
        "  <style>\n"
        "    header { padding-block: 24px; border-bottom: 1px solid var(--color-border); }\n"
        "    main { padding-block: 96px; }\n"
        "    p { margin-top: 16px; }\n"
        "    a { color: var(--color-primary); text-underline-offset: 4px; }\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f'  <header><div class="site-width"><a href="{base}/">{escape(name)}</a></div></header>\n'
        '  <main class="site-width">\n'
        "    <h1>Page not found</h1>\n"
        "    <p>The link may be out of date, or the page may have moved.</p>\n"
        f'    <p><a href="{base}/">Go to the home page</a></p>\n'
        f"{''.join(contacts)}"
        "  </main>\n"
        "</body>\n"
        "</html>\n",
        encoding="utf-8",
    )
