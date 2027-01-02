"""Which kind of web project is this: plain files, Next.js, or none that can be checked?"""

from __future__ import annotations

import re
from collections.abc import Collection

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
