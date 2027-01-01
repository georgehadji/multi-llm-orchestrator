"""
Web Project Assembler
=====================
Author: Reasonix

Assembles raw task outputs (task_XXX_code_generation.html, .js, .css) into a
coherent, browser-ready web project structure:

    app/
    ├── index.html       ← best HTML task, with OG/CSP/security tags injected
    ├── style.css        ← extracted from all inline <style> blocks + .css tasks
    ├── script.js        ← extracted from all inline <script> blocks + .js tasks
    ├── favicon.svg      ← generated placeholder
    └── site.webmanifest ← generated manifest

Runs AFTER task output collection, as a counterpart to the Python
``ProjectAssembler``. Only active for non-Python projects.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from .models import ProjectState, TaskType

logger = logging.getLogger("orchestrator.web_assembler")

# ── Default OG / security tags injected if missing ──────────────────────────

_DEFAULT_OG_TAGS = """\
    <!-- Open Graph -->
    <meta property="og:title" content="{title}">
    <meta property="og:description" content="{description}">
    <meta property="og:image" content="og-image.png">
    <meta property="og:image:width" content="1200">
    <meta property="og:image:height" content="630">
    <meta property="og:url" content="">
    <meta property="og:type" content="website">
    <meta property="og:site_name" content="{title}">
    <!-- Twitter Card -->
    <meta name="twitter:card" content="summary_large_image">
    <meta name="twitter:title" content="{title}">
    <meta name="twitter:description" content="{description}">
    <meta name="twitter:image" content="og-image.png">
    <!-- Security -->
    <meta http-equiv="Content-Security-Policy" content="default-src 'self'; script-src 'self' https://cdnjs.cloudflare.com; style-src 'self' 'unsafe-inline'; img-src 'self' data: https:; font-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; form-action 'self';">
    <meta http-equiv="X-Content-Type-Options" content="nosniff">
    <meta http-equiv="X-Frame-Options" content="DENY">
    <meta name="referrer" content="strict-origin-when-cross-origin">"""

_FAVICON_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <circle cx="50" cy="50" r="48" fill="#1a1a2e" stroke="#e94560" stroke-width="2"/>
  <text x="50" y="68" text-anchor="middle" font-size="50" fill="#e94560">✦</text>
</svg>"""

_SITE_WEBMANIFEST: dict[str, Any] = {
    "start_url": ".",
    "display": "standalone",
    "theme_color": "#1a1a2e",
    "background_color": "#0f0f23",
    "icons": [{"src": "favicon.svg", "sizes": "any", "type": "image/svg+xml"}],
}

# An inline <script> that holds JavaScript: no src, and no type for data such as JSON-LD.
_INLINE_SCRIPT = re.compile(
    r"""<script(?![^>]*\bsrc\s*=)"""
    r"""(?![^>]*\btype\s*=\s*["']?(?!["'\s>]|module\b|(?:text|application)/(?:java|ecma)script\b))"""
    r"""[^>]*>(.*?)</script>""",
    re.DOTALL | re.IGNORECASE,
)


# A static import or export, which a browser accepts only in a module
_MODULE_CODE = re.compile(
    r"""^\s*(?:import(?:\s+[\w{*]|\s*[{*"'])|export(?:\s+\w|\s*[{*]))""", re.MULTILINE
)


_INLINE_STYLE = re.compile(r"<style([^>]*)>(.*?)</style>", re.DOTALL | re.IGNORECASE)

# The page's own references to the two files that are written beside it
_LINKS_CSS = re.compile(r"""href\s*=\s*["']?\.?/?style\.css\b""", re.IGNORECASE)
_LINKS_JS = re.compile(
    r"""<script\b[^>]*\bsrc\s*=\s*["']?\.?/?script\.js\b[^>]*>\s*</script>""", re.IGNORECASE
)


class WebProjectAssembler:
    """Assembles raw task outputs into a coherent web project."""

    def assemble(self, output_dir: Path, state: ProjectState) -> list[str]:
        """
        Entry point. Scans task outputs, extracts HTML/CSS/JS, writes app/.

        Returns list of created file paths relative to output_dir.
        """
        app_dir = output_dir / "app"
        app_dir.mkdir(parents=True, exist_ok=True)

        # Collect all task outputs by extension
        css_parts: list[str] = []
        js_parts: list[str] = []
        best_html: str = ""
        best_output: str = ""

        for task_id in state.execution_order or state.results:
            result = state.results.get(task_id)
            task = state.tasks.get(task_id)
            if not result or not result.output:
                continue

            output = result.output
            ext = _guess_ext(task, output)

            if ext == ".html":
                # Track the best (largest) HTML file for index.html
                html = _extract_code(output, ext)
                if len(html) > len(best_html):
                    best_html, best_output = html, output
            elif ext == ".css":
                css_parts.append(_extract_code(output, ext))
            elif ext in (".js", ".ts"):
                js_parts.append(_extract_code(output, ext))

        # The same answer may hold the two files that the page links.
        if _LINKS_CSS.search(best_html):
            css_parts += _extract_blocks(best_output, "css")
        if _LINKS_JS.search(best_html):
            js_parts += _extract_blocks(best_output, "js", "javascript")

        # Also extract inline <style> and <script> from that page. Code of the pages
        # that are not written would clash with it, as in two "const app".
        css_parts = [css for css in (*css_parts, _extract_inline_css(best_html)) if css.strip()]
        js_parts = [js for js in (*js_parts, _extract_inline_js(best_html)) if js.strip()]

        created: list[str] = []

        # ── Write index.html ─────────────────────────────────────────────
        if best_html:
            title = state.project_description[:60]
            description = state.success_criteria[:150] if state.success_criteria else title
            index_html = _inject_meta_tags(
                _strip_inline_css_js(best_html), title=title, description=description
            )
            index_html = _link_assets(
                index_html,
                css=bool(css_parts),
                js=bool(js_parts),
                module=any(_MODULE_CODE.search(js) for js in js_parts),
            )
            (app_dir / "index.html").write_text(index_html, encoding="utf-8")
            created.append("index.html")
            logger.info("Web Assembler: wrote index.html (%d chars)", len(index_html))
        else:
            logger.warning("Web Assembler: no HTML content found — creating minimal index.html")
            _write_minimal_html(app_dir, state)
            created.append("index.html")

        # ── Write style.css ──────────────────────────────────────────────
        if css_parts:
            combined_css = "\n\n/* --- next section --- */\n\n".join(css_parts)
            (app_dir / "style.css").write_text(combined_css, encoding="utf-8")
            created.append("style.css")
            logger.info("Web Assembler: wrote style.css (%d chars)", len(combined_css))

        # ── Write script.js ──────────────────────────────────────────────
        if js_parts:
            combined_js = "\n\n// --- next section ---\n\n".join(js_parts)
            (app_dir / "script.js").write_text(combined_js, encoding="utf-8")
            created.append("script.js")
            logger.info("Web Assembler: wrote script.js (%d chars)", len(combined_js))

        # ── Write favicon + manifest ─────────────────────────────────────
        (app_dir / "favicon.svg").write_text(_FAVICON_SVG, encoding="utf-8")
        created.append("favicon.svg")
        name = state.project_description[:40]
        manifest = json.dumps(
            {"name": name, "short_name": name, **_SITE_WEBMANIFEST}, indent=2, ensure_ascii=False
        )
        (app_dir / "site.webmanifest").write_text(manifest, encoding="utf-8")
        created.append("site.webmanifest")

        return created


# ── Internal helpers ──────────────────────────────────────────────────────────


def _guess_ext(task: Any, output: str) -> str:
    """Guess file extension from task type + output content."""
    from .output_writer import _ext_for as _writer_ext_for

    try:
        target_lang = getattr(task, "target_language", "") or ""
        return _writer_ext_for(
            task.type if task else TaskType.CODE_GEN, output, target_language=target_lang
        )
    except Exception:
        # Fallback: check content for HTML tags
        if re.search(r"<!DOCTYPE\s+html|<html|<head|<body", output, re.IGNORECASE):
            return ".html"
        # Check for JS patterns
        if re.search(r"^(import |const |let |function |'use strict')", output, re.MULTILINE):
            return ".js"
        return ".html"  # default for web projects


def _extract_code(output: str, ext: str) -> str:
    """Return the code in a task output, without the prose and fences around it."""
    from .output_writer import _extract_code_for_py_task

    return _extract_code_for_py_task(output, f"file{ext}").strip()


def _extract_blocks(output: str, *langs: str) -> list[str]:
    from .output_writer import _code_blocks

    return [code.strip() for lang, code in _code_blocks(output) if lang in langs]


def _extract_inline_css(html: str) -> str:
    """Extract content from <style> blocks in HTML."""
    parts = []
    for attributes, css in _INLINE_STYLE.findall(html):
        media = re.search(r"""\bmedia\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""", attributes)
        css = css.strip()
        if css and media:
            css = f"@media {media[1] or media[2] or media[3] or 'all'} {{\n{css}\n}}"
        if css:
            parts.append(css)
    return "\n\n".join(parts)


def _extract_inline_js(html: str) -> str:
    """Extract content from non-CDN <script> blocks in HTML."""
    return "\n\n".join(m.strip() for m in _INLINE_SCRIPT.findall(html) if m.strip())


def _strip_inline_css_js(html: str) -> str:
    """Remove inline <style> and non-CDN <script> blocks from HTML."""
    # Remove <style> blocks
    html = _INLINE_STYLE.sub("", html)
    # Remove non-CDN <script> blocks
    return _INLINE_SCRIPT.sub("", html)


def _link_assets(html: str, *, css: bool, js: bool, module: bool) -> str:
    """Reference style.css and script.js, which hold what was cut out of the page."""
    if css and not _LINKS_CSS.search(html):
        html = _insert_before(
            r"</head>|<body\b", '<link rel="stylesheet" href="style.css">\n', html
        )
    if js:
        kind = 'type="module" ' if module else ""
        tag = f'<script {kind}src="script.js" defer></script>'
        # The file now also holds inline code, which expects the page to be there.
        html, linked = _LINKS_JS.subn(tag, html, count=1)
        if not linked:
            html = _insert_before(r"</body>|</html>|\Z", tag + "\n", html)
    return html


def _insert_before(pattern: str, tag: str, html: str) -> str:
    """Insert *tag* before *pattern*, or after the start of a page that has no such tag."""
    found = re.finditer(rf"<!--.*?-->|({pattern})", html, re.IGNORECASE | re.DOTALL)
    at = next((m.start() for m in found if m[1] is not None), None)
    if at is None:
        start = r"(?:\s*(?:<!doctype[^>]*>|<html[^>]*>|<meta[^>]*>|<title[^>]*>.*?</title>))*"
        at = re.match(start, html, re.IGNORECASE | re.DOTALL).end()
    return html[:at] + tag + html[at:]


def _inject_meta_tags(html: str, title: str = "", description: str = "") -> str:
    """Inject OG, Twitter Card, CSP, and security meta tags into <head> if missing."""
    tags = _DEFAULT_OG_TAGS.format(title=title or "Project", description=description or "")

    # Only inject if <head> exists and OG tags are missing
    if "<head" not in html.lower():
        return html
    if "og:title" in html.lower():
        logger.debug("OG tags already present — skipping injection")
        return html

    # Insert after <head> or after <meta charset> if present
    charset_match = re.search(r"<meta\s+charset[^>]*>", html, re.IGNORECASE)
    if charset_match:
        insert_pos = charset_match.end()
        html = html[:insert_pos] + "\n" + tags + "\n" + html[insert_pos:]
    else:
        head_match = re.search(r"<head[^>]*>", html, re.IGNORECASE)
        if head_match:
            insert_pos = head_match.end()
            html = html[:insert_pos] + "\n" + tags + "\n" + html[insert_pos:]

    return html


def _write_minimal_html(app_dir: Path, state: ProjectState) -> None:
    """Write a minimal index.html when no HTML content is found."""
    title = state.project_description[:60]
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    {_DEFAULT_OG_TAGS.format(title=title, description=state.success_criteria[:150])}
    <link rel="stylesheet" href="style.css">
    <link rel="icon" type="image/svg+xml" href="favicon.svg">
    <link rel="manifest" href="site.webmanifest">
</head>
<body>
    <h1>{title}</h1>
    <p>Generated by AI Orchestrator — see <code>script.js</code> for logic.</p>
    <script src="script.js" defer></script>
</body>
</html>"""
    (app_dir / "index.html").write_text(html, encoding="utf-8")
