"""Which kind of web project is this: plain files, Next.js, or none that can be checked?"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping

from ..design.catalogs.product_design import design_advice
from ..models import Task
from .static_site import StaticSite
from .web_project import WebStack, is_web, web_stack

WebKind = StaticSite | WebStack

# "no React" and "without a framework" name what is not wanted.
_UNWANTED = re.compile(r"\b(?:no|not|without|never|instead of|rather than)\b[^.;:\n]*")
_NEXT = re.compile(r"\bnext\.?js\b")
_PYTHON = re.compile(
    r"\b(?:fastapi|django|flask|(?:in|using|with) python(?!(?:'s| -m) http)|"
    r"python (?:\w+ )?(?:api|app|backend|cli|package|program|script|server|service|tool|web))\b"
)
_SITE = re.compile(
    r"\b(?:html5?|websites?|web ?pages?|landing pages?|home ?page|static site|"
    r"(?:online|web) ?(?:shop|store)|storefront|portfolio site)\b"
)
# What a folder of plain files cannot be, or what was asked for by name.
_MORE_THAN_FILES = re.compile(
    r"\b(?:react|preact|vue(?:\.?js)?|svelte(?:kit)?|angular|nuxt|astro|remix|gatsby|solid\.?js|"
    r"typescript|tailwind|webpack|vite|express(?:\.?js)?|nest\.?js|php|laravel|wordpress|rails|"
    r"graphql|postgres\w*|mysql|mongodb|websockets?|node\.?js (?:api|backend|server|service)|"
    r"(?:rest|backend) api|microservices?|julia)\b"
)


def web_kind(request: str) -> WebKind | None:
    """Return the kind of web project that *request* asks for, if it can be planned."""
    text = _UNWANTED.sub(" ", request.lower())
    if _PYTHON.search(text):
        return None
    if _NEXT.search(text):
        return web_stack(text)
    if _SITE.search(text) and not _MORE_THAN_FILES.search(text):
        return StaticSite()
    return None


def kind_of_files(paths: Collection[str], request: str) -> WebKind | None:
    """Return the kind of web project that these files make, or None."""
    if is_web(paths):
        return web_stack(_UNWANTED.sub(" ", request.lower()))
    if "index.html" in paths and not any(path.endswith((".py", ".tsx")) for path in paths):
        return StaticSite()
    return None


_CHOOSE = (
    "This file holds the one visual design of the whole website. Define its colours, fonts, "
    "corners and shadows as CSS variables, and style the shared parts, such as buttons and links, "
    "here. What the project says about its look comes first. Otherwise choose one direction of the "
    "frontend-design skill that visitors of this business would trust, name it in the first "
    "comment, and keep to it. Only fonts that the file rules allow can be loaded: without web "
    "fonts, pick a system font list of the same character."
)


def add_design_advice(tasks: Mapping[str, Task], request: str) -> None:
    """Tell the author of the first stylesheet to choose the design, and what fits the trade."""
    sheet = next((t for t in tasks.values() if t.target_path.endswith(".css")), None)
    if sheet is None:
        return
    advice = design_advice(request)
    if advice:
        advice = f"\n\nStarting points for this trade, from UI UX Pro Max:\n{advice}"
    sheet.prompt += f"\n\n{_CHOOSE}\n\nThe project: {request}{advice}"
