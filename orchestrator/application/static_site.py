"""A website of plain HTML, CSS and JavaScript: its file plan and its checks.

No framework, no packages and no build step. A folder of files that any web server shows.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Collection, Iterator, Mapping
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import PurePosixPath
from xml.etree import ElementTree

from ..domain.ports import ProjectProbePort, ProjectProbeResult
from ..domain.project_commands import PAGE_SCRIPT, SITE_CHECK_LINE, TEST_SITE
from ..models import Task, TaskType
from .project_layout import LayoutKind, Problem, unwritten
from .web_project import exported_names, imports_of, without_comments

_PLANNING_RULES = f"""FILE PLAN (required if the project needs code, else ignore this part):
- This is one website of plain HTML, CSS and JavaScript files. It has no framework, no npm
  package, no build step and no server code. Give every code_generation task a
  "target_path": the one file it writes, relative to the project root. One task writes one
  file, and no two tasks write the same file.
- Pages are in the root: "index.html" and, for example, "cart.html". A page that shows one of
  many things is one file that reads its address, such as "product.html?id=3". Styles are in
  "css/", scripts are ES modules in "js/", sample data is JSON in "data/", pictures are SVG
  files in "images/".
- Only if each of many things needs its own page with its details in the page source: plan
  "{PAGE_SCRIPT}". It is an ES module for Node, without packages, that reads the JSON in
  "data/" and writes one page for each entry, such as "products/blue-shirt.html" for the entry
  of "data/products.json" with that "slug" (or "id"). Do not plan those pages. The script runs
  after the files are written.
- Keep logic that can be tested, such as prices and filters, in modules that do not touch the
  page. A module that every page loads, such as "js/layout.js", adds only behaviour: it opens
  the menu and counts the cart. It does not write the header, the menu or the footer.
- "index.html" holds the header, menu and footer in its HTML. Every other page depends on it
  and copies them, with the same classes, so that they show at once and without scripts.
- One stylesheet, "css/styles.css", sets the colours, fonts and shared parts of every page. Its
  author chooses the look, so a prompt names colours or fonts only if the project does.
- Plan every file that another file uses, pictures included. Every product, article or person
  has its own picture, one task each, named after its slug or id. The prompt says what it
  shows, in the right kind, shape and colour: a boot is not a sneaker. Only if there are more
  than 40, things of the same kind, shape and colour share one. Plan no second picture of a
  thing, unless the project asks for it.
- On a page about one thing, the picture stands beside the name, price and button on a desktop
  screen, and all of them are visible without scrolling. Say so in the prompts of the page and
  of the styles.
- "dependencies" must list the tasks that write the files which this task's file uses. Data
  and scripts come before the pages, and the styles come last, when the pages exist.
- Plan two to four tests of the logic for Node's own test runner, such as
  "tests/cart.test.js". They are code_generation tasks. Never plan a test, a check or a review
  as an evaluation task.
- Do not plan package.json, README.md or a server: they are not needed or are generated.
  Nothing can be installed or run, so do not plan a task for that.
- Every prompt says what its file must provide, so that other files fit: the names that a
  script exports, the ids and classes that scripts and styles look for, and the fields of the
  data. Use the same names in every prompt. Keep each prompt under 120 words."""

_WRITING_RULES = (
    "This is a website of plain HTML, CSS and JavaScript: no framework, no package, no build "
    "step. Use only files listed above, and do not write a stand-in for another file. Load "
    "nothing from another website: no CDN, no web font, no remote picture. Write addresses "
    "relative to the page, such as `css/styles.css`, without a slash in front. Scripts are ES "
    'modules: a page loads them with `<script type="module" src="js/...">`, and an import '
    "names the file with its ending, such as `import { total } from './cart.js'`. Load JSON "
    "with `fetch`, and build its address with `new URL('../data/...', import.meta.url)`. A "
    "module with logic does nothing with the page while it is imported, so that tests can "
    "import it in Node. Every page has a language, a title, a viewport tag and a main heading, "
    "works at 375 pixels wide without scrolling sideways, and can be used with a keyboard. The "
    "header, menu and footer are in the HTML of every page, not added by a script. Nothing may "
    "move while a page loads: every picture has `width` and `height`, and the styles reserve "
    "the height of everything that a script fills in, such as with `min-height`. A path of "
    "links, such as Home / Shoes / Boot, shows no list numbers. A picture leaves room for the "
    "text beside it, and is never taller than the screen. Styles fit the HTML as it is, also "
    "the HTML that scripts make: every class that a link, a button or a layout has gets its "
    "rules under that very name. A "
    "page that needs something from its address shows a helpful message without it. Put text "
    "from data or visitors on the page with `textContent`, not `innerHTML`. Tests use "
    "`node:test` and `node:assert/strict` only. "
    f"{PAGE_SCRIPT}, if it is listed, uses only modules of Node, finds files from its own "
    "address and not from the current folder, makes the folder of the pages, deletes the "
    ".html files that are in it, so that no page of a removed entry stays, writes one page "
    "for every entry with its details in the HTML, and escapes the text it puts there. Those "
    "pages are one folder deep, so their addresses start with `../`, such as "
    "`../css/styles.css`. Every script they use must work from there too."
)

_GENERATED = frozenset({"package.json", "package-lock.json", "README.md", ".gitignore"})
_SCRIPTS = (".js", ".mjs")
_ASSETS = r"(?:svg|png|jpe?g|webp|avif|gif|ico|json|css|js|mjs|html|woff2?|mp4|webm|pdf)"
_CSS_ADDRESS = re.compile(r"url\(\s*['\"]?([^'\")]+)['\"]?\s*\)|@import\s+['\"]([^'\"]+)['\"]")
_CSS_COMMENT = re.compile(r"/\*.*?\*/", re.S)
# Text in a script or in data that is clearly the address of a file.
_NAMED_FILE = re.compile(
    rf"['\"`]((?:\.{{0,2}}/)?(?:[\w.-]+/)*[\w.-]+\.{_ASSETS})(?:[?#][^'\"`]*)?['\"`]"
)
_REMOTE_FETCH = re.compile(r"\bfetch\(\s*['\"`](https?://[^'\"`]+)")
_LOADS = {
    "img": ("src", "srcset"),
    "script": ("src",),
    "source": ("src", "srcset"),
    "video": ("src", "poster"),
    "audio": ("src",),
    "iframe": ("src",),
    "use": ("href", "xlink:href"),
    "image": ("href", "xlink:href"),
}
_LOADING_LINKS = {"stylesheet", "icon", "preload", "modulepreload", "manifest", "apple-touch-icon"}


# A page that the page script may write: one folder deep.
_MADE_PAGE = re.compile(r"(?!(?:css|js|data|images|scripts|templates|tests)/)[\w-]+/[\w.-]+\.html$")
_OPENED = 5


class _Page(HTMLParser):
    """Collects what a page loads, where it links to, and what it contains."""

    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=True)
        self.loads: list[str] = []
        self.links: list[str] = []
        self.tags: set[str] = set()
        self.has_viewport = self.has_language = False
        self.scripts: list[str] = []
        self.styles: list[str] = []
        self._inside = ""
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = {name: value or "" for name, value in attrs}
        self.tags.add(tag)
        self.has_viewport |= tag == "meta" and values.get("name", "").lower() == "viewport"
        self.has_language |= tag == "html" and bool(values.get("lang"))
        for name in _LOADS.get(tag, ()):
            if name == "srcset":
                parts = values.get(name, "").split(",")
                self.loads += [part.split()[0] for part in parts if part.strip()]
            elif values.get(name):
                self.loads.append(values[name])
        if tag == "link" and values.get("href"):
            if _LOADING_LINKS & set(values.get("rel", "").lower().split()):
                self.loads.append(values["href"])
        elif tag in ("a", "area", "form"):
            self.links += filter(None, [values.get("href"), values.get("action")])
        if values.get("style"):
            self.styles.append(values["style"])
        self._inside = tag if tag in ("script", "style") and not values.get("src") else ""

    def handle_endtag(self, tag: str) -> None:
        self._inside = ""

    def handle_data(self, data: str) -> None:
        if self._inside:
            (self.scripts if self._inside == "script" else self.styles).append(data)


def _is_test(path: str) -> bool:
    return path.startswith("tests/") or ".test." in path


def _runs_in_node(path: str) -> bool:
    return _is_test(path) or path.startswith("scripts/")


def _pages(files: Collection[str]) -> list[str]:
    return sorted(
        path
        for path in files
        if path.endswith(".html") and not _is_test(path) and not path.startswith("templates/")
    )


def _find(address: str, base: str, files: Collection[str]) -> tuple[str, bool]:
    """Return (the file an address means, whether it is there). "" for no project file."""
    address = re.split(r"[?#]", address.strip(), maxsplit=1)[0]
    if not address or "${" in address or re.match(r"[a-z][a-z0-9+.-]*:|//", address, re.I):
        return "", True
    joined = address[1:] if address.startswith("/") else posixpath.join(base, address)
    path = posixpath.normpath(joined)
    if path == "." or address.endswith("/"):
        path = posixpath.normpath(posixpath.join(path, "index.html"))
    return path, path in files


def _is_remote(address: str) -> bool:
    return bool(re.match(r"(?:https?:)?//", address.strip(), re.I))


class StaticSite:
    """A website of plain files."""

    planning_rules = _PLANNING_RULES
    layout = LayoutKind(_GENERATED, _WRITING_RULES, python=False, pages_last=True)

    def place(self, tasks: Mapping[str, Task]) -> None:
        """Tidy the planned paths."""
        for task in tasks.values():
            if task.type == TaskType.CODE_GEN and task.target_path:
                task.target_path = task.target_path.strip().lstrip("/").removeprefix("./")

    def missing(self, paths: Collection[str]) -> list[str]:
        """Return the files that no website can do without."""
        return [] if "index.html" in paths else ["no file is index.html, the home page"]

    def settings(self, files: Mapping[str, str]) -> dict[str, str]:
        """Return the files that are the same for every website."""
        # It names no package. Node reads from it that the scripts are ES modules.
        manifest = {"private": True, "type": "module", "scripts": {"test": TEST_SITE}}
        return {"package.json": json.dumps(manifest, indent=2) + "\n"}

    def has_tests(self, files: Collection[str]) -> bool:
        """True when Node has tests to run."""
        return any(re.search(r"\.test\.m?js$", path) for path in files)

    def exports(self, files: Mapping[str, str]) -> str:
        """List what each script exports and each page contains, for the author of a repair."""
        lines = []
        for path, text in files.items():
            if path.endswith(_SCRIPTS) and not _runs_in_node(path):
                lines.append(f"- {path} exports: {', '.join(sorted(exported_names(text) or ()))}")
            elif path.endswith(".html"):
                ids = sorted(set(re.findall(r"\bid=[\"']([\w-]+)", text)))
                lines.append(f"- {path} has the ids: {', '.join(ids[:60])}")
        return "\n".join(lines)

    def check(self, files: Mapping[str, str], planned: Mapping[str, Task]) -> list[Problem]:
        """Return what does not fit together. Nothing is run."""
        problems = unwritten(files, planned)
        for path, text in files.items():
            if path.startswith("templates/"):
                continue  # not a page yet: the page script fills it in
            if path.endswith(".html"):
                problems += _check_page(path, text, files)
            elif path.endswith(".css"):
                problems += _check_styles(path, text, files)
            elif path.endswith(_SCRIPTS):
                problems += _check_script(path, text, files)
            elif path.endswith(".json"):
                try:
                    json.loads(text)
                except ValueError as exc:
                    problems.append(Problem(path, f"is no valid JSON: {exc}"))
                else:
                    problems += _check_named_files(path, text, files)
            elif path.endswith(".svg"):
                try:
                    ElementTree.fromstring(text)  # nosec B314 - own output, not expanded further
                except ElementTree.ParseError as exc:
                    problems.append(Problem(path, f"is no valid SVG: {exc}"))
        made = {path for path in files if path not in {t.target_path for t in planned.values()}}
        if PAGE_SCRIPT in files:
            problems = [_for_the_script(problem, made) for problem in problems]
            if not any(_MADE_PAGE.match(path) for path in made):
                # The script has not run yet, so links to its pages cannot be checked.
                problems = [p for p in problems if not _MADE_PAGE.match(p.missing)]
            problems = [
                replace(p, missing="") if _MADE_PAGE.match(p.missing) else p for p in problems
            ]
        return list(dict.fromkeys(problems))

    async def make_pages(
        self, probe: ProjectProbePort, files: Mapping[str, str]
    ) -> tuple[dict[str, str], list[Problem]]:
        """Run the page script, if there is one. Return its pages, and what is wrong."""
        if PAGE_SCRIPT not in files:
            return {}, []
        written, error = await probe.run_page_script({**self.settings(files), **files}, PAGE_SCRIPT)
        if written is None:
            return {}, [Problem(PAGE_SCRIPT, f"fails:\n{error}")] if error else []
        made = {
            path: text
            for path, text in written.items()
            if _MADE_PAGE.match(path) and path not in files
        }
        if not made:
            return {}, [Problem(PAGE_SCRIPT, "writes no page, such as products/blue-shirt.html")]
        return made, _entries_without_page(files, made)

    async def try_out(
        self, probe: ProjectProbePort, files: Mapping[str, str], made: Collection[str] = ()
    ) -> tuple[list[Problem], ProjectProbeResult | None]:
        """Open every page in a browser and run the tests."""
        whole = {**self.settings(files), **files}
        opened = [path for path in _pages(files) if path not in made] + sorted(made)[:_OPENED]
        asked = sorted(made)[_OPENED:]
        result = await probe.try_out_site(whole, opened, asked, self.has_tests(files))
        if result is None or not result.installed:
            return [], result
        problems = []
        if result.started is False:
            found = _page_problems(result.error, files)
            problems += [_for_the_script(problem, made) for problem in found]
        if result.tests_ok is False:
            log = result.tests_error
            named = [p for p in re.findall(r"([\w./-]+\.m?js)[:\s]", log) if p]
            known = [f for p in named for f in files if p.endswith(f) and not f.endswith(".html")]
            code = next((p for p in known if not _is_test(p)), known[0] if known else "")
            problems.append(Problem(code, f"tests fail ({result.tests_summary}):\n{log}"))
        return problems, result

    def verdict(self, probe: ProjectProbeResult | None, whole: bool) -> list[str]:
        """Return the report lines. *whole* is False when files are missing or do not fit."""
        if probe is None or not probe.installed:
            if not whole:
                reason = "files are missing or do not fit together"
            elif probe is None:
                reason = "that needs Docker"
            else:
                reason = f"the browser could not be set up: {probe.error}"
            return [
                f"Pages opened in a browser: not tested ({reason})",
                f"Tests: not tested ({reason})",
            ]
        opened = {True: "yes, without errors", False: "NO", None: "not tested"}[probe.started]
        return [
            f"Pages opened in a browser, at phone and desktop width: {opened}",
            f"Tests: {probe.tests_summary or 'not tested, the project has none'}",
            "Not tested: clicking through the pages",
        ]


def _for_the_script(problem: Problem, made: Collection[str]) -> Problem:
    """A page that the script made is repaired in the script."""
    if problem.path not in made or not _MADE_PAGE.match(problem.path):
        return problem
    return replace(problem, path=PAGE_SCRIPT, message=f"{problem.path} {problem.message}")


def _entries_without_page(files: Mapping[str, str], made: Collection[str]) -> list[Problem]:
    """Compare data/products.json with the pages in products/."""
    problems = []
    for folder in sorted({path.split("/")[0] for path in made}):
        try:
            entries = json.loads(files.get(f"data/{folder}.json", "[]"))
        except ValueError:
            continue  # reported already
        if isinstance(entries, dict):
            entries = entries.get(folder, [])
        names = [
            {str(entry[key]) for key in ("slug", "id") if key in entry}
            for entry in entries
            if isinstance(entry, dict)
        ]
        lost = [
            sorted(any_of)[0]
            for any_of in names
            if any_of and not any(f"{folder}/{name}.html" in made for name in any_of)
        ]
        if lost:
            message = f"writes no page in {folder}/ for: {', '.join(lost[:20])}"
            problems.append(Problem(PAGE_SCRIPT, message))
    return problems


def _check_page(path: str, text: str, files: Mapping[str, str]) -> Iterator[Problem]:
    page, folder = _Page(text), posixpath.dirname(path)
    for what, there in (
        ("a <title>", "title" in page.tags),
        ('a viewport tag, `<meta name="viewport" ...>`', page.has_viewport),
        ('a language, `<html lang="...">`', page.has_language),
    ):
        if not there:
            yield Problem(path, f"has no {what.removeprefix('a ')}")
    for address in page.loads:
        if _is_remote(address):
            yield Problem(path, f"loads {address} from another website. Use a file of the project")
    for address in [*page.loads, *page.links]:
        target, there = _find(address, folder, files)
        if not there:
            yield Problem(path, f"uses {address}, which is no file of this project", target)
    for style in page.styles:
        yield from _check_styles(path, style, files)
    for script in page.scripts:
        yield from _check_script(path, script, files)


def _check_styles(path: str, text: str, files: Mapping[str, str]) -> Iterator[Problem]:
    for pair in _CSS_ADDRESS.findall(_CSS_COMMENT.sub("", text)):
        address = pair[0] or pair[1]
        if _is_remote(address):
            yield Problem(path, f"loads {address} from another website. Use a file of the project")
            continue
        target, there = _find(address, posixpath.dirname(path), files)
        if not there:
            yield Problem(path, f"uses {address}, which is no file of this project", target)


def _check_script(path: str, text: str, files: Mapping[str, str]) -> Iterator[Problem]:
    text = without_comments(text)
    for source, names in imports_of(text):
        if source.startswith("node:") and _runs_in_node(path):
            continue
        if not source.startswith(("./", "../", "/")):
            yield Problem(
                path, f"imports {source}, and a browser finds only files: start with ./ or ../"
            )
            continue
        target, there = _find(source, posixpath.dirname(path), files)
        if not there:
            yield Problem(path, f"imports {source}, which is no file of this project", target)
        elif target.endswith(_SCRIPTS):
            known = exported_names(files[target])
            lost = [name for name in names if known is not None and name not in known]
            if lost:
                has = ", ".join(sorted(known or ())) or "nothing"
                yield Problem(path, f"imports {', '.join(lost)} from {source}, which exports {has}")
    for address in _REMOTE_FETCH.findall(text):
        yield Problem(path, f"loads {address} from another website. Use a file of the project")
    if not _runs_in_node(path):
        yield from _check_named_files(path, text, files)


def _check_named_files(path: str, text: str, files: Mapping[str, str]) -> Iterator[Problem]:
    """Check file names in text. They can be relative to this file or to a page."""
    folders = {posixpath.dirname(path), *(posixpath.dirname(page) for page in _pages(files))}
    for address in dict.fromkeys(_NAMED_FILE.findall(text)):
        if "/" not in address and not address.endswith(".html"):
            continue  # a bare name can be the end of an address that the code puts together
        found = [_find(address, folder, files) for folder in sorted(folders)]
        if not any(there for _, there in found):
            inside = next((p for p, _ in found if not p.startswith("..")), "")
            yield Problem(path, f"names {address}, which is no file of this project", inside)


def _page_problems(log: str, files: Mapping[str, str]) -> list[Problem]:
    """Return the findings of the browser, for the file that each one names."""
    found: dict[str, list[str]] = {}
    for page, message in re.findall(rf"^{SITE_CHECK_LINE} (\S+) (.+)$", log, re.M):
        named = (PurePosixPath(p).as_posix() for p in re.findall(r"([\w./-]+\.\w+):\d+", message))
        path = next((p.lstrip("/") for p in named if p.lstrip("/") in files), page)
        found.setdefault(path if path in files else "", []).append(f"{page}: {message}")
    if not found:
        return [Problem("", f"the pages could not be opened:\n{log}")]
    return [
        Problem(path, "in the browser:\n  " + "\n  ".join(dict.fromkeys(messages).keys()))
        for path, messages in found.items()
    ]
