"""A Next.js project out of many tasks: its file plan, its settings files and its checks.

The counterpart of ``project_layout`` for TypeScript. The settings files are written here
and not by a model: they are the same for every project, and one wrong version breaks it.
"""

from __future__ import annotations

import json
import posixpath
import re
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..domain.ports import ProjectProbePort, ProjectProbeResult
from ..models import Task, TaskType
from ..scaffold.templates.nextjs import FILES as _SCAFFOLD
from .project_layout import LayoutKind, Problem, unwritten

_RULES = """FILE PLAN (required if the project needs code, else ignore this part):
- This is one Next.js {major} project with React {react}, the App Router, TypeScript and
  Tailwind CSS {tailwind}. Give every code_generation task a "target_path": the one file it
  writes, relative to the project root. One task writes one file, and no two tasks write
  the same file.
- All code is under "src/": pages in "src/app/", components in "src/components/", the rest
  in "src/lib/". Plan "src/app/layout.tsx", "src/app/page.tsx" and "src/app/globals.css".
- Plan every file that another file imports. shadcn/ui components are project files too:
  plan each one that is used, such as "src/components/ui/button.tsx", and "src/lib/utils.ts"
  with `cn`. Plan "src/lib/types.ts" when files share types.
- "dependencies" must list the tasks that write the files which this task's file imports.
- Sample data is a code_generation task with a path such as "src/data/products.json".
- {design} Plan "next.config.mjs" only if pages show images of another website.
- Plan two to four Jest tests of the logic, such as "tests/cart.test.ts". They are
  code_generation tasks. Never plan a test, a check or a review as an evaluation task.
- Do not plan package.json, tsconfig.json, the Jest or PostCSS settings, or README.md: they
  are generated. Nothing can be installed or run, so do not plan a task for that.
- Every prompt says what its file must export, by name and with its props or parameters, so
  that other files can use it. Keep each prompt under 120 words."""

_WRITING_RULES = (
    "The project uses Next.js {major}, React {react} and Tailwind CSS {tailwind}. {style} "
    "{params} "
    "Import project files as `@/...`, where `@` is the folder src, and only files listed "
    "above. Do not write a stand-in for another file. Use named exports as the list says; a "
    'page or layout has a default export. Start a file with "use client" if it uses state, '
    "effects, event handlers or browser storage. Read browser storage only after the page is "
    "shown, so that server and browser show the same. `useSearchParams` needs a <Suspense> "
    "around its component. Write strict TypeScript without `any`. Do not use "
    "`next/font/google`: the build has no network access. There are no image files, so draw "
    "with CSS or inline SVG unless the project names image addresses."
)


@dataclass(frozen=True)
class WebStack:
    """The versions of one project. They must fit together, so they are chosen here."""

    major: int
    tailwind: int

    @property
    def react(self) -> int:
        """The React version that this Next.js version is made for."""
        return 18 if self.major < 15 else 19

    def _fill(self, text: str) -> str:
        if self.tailwind < 4:
            design = 'Plan "tailwind.config.ts" only if the design needs its own colors or fonts.'
            style = "Colors and fonts of the design are in tailwind.config.ts, if that is listed."
        else:
            design = (
                'Colors and fonts of the design belong in "src/app/globals.css", in `@theme`. '
                "There is no tailwind.config file."
            )
            style = (
                'globals.css starts with `@import "tailwindcss";` and sets colors and fonts in '
                "`@theme`. There is no tailwind.config file and no `@tailwind` line."
            )
        params = (
            "`params` and `searchParams` of a page are promises: type them so and await them."
            if self.major >= 15
            else "`params` and `searchParams` of a page are plain objects."
        )
        values = {"major": self.major, "react": self.react, "tailwind": self.tailwind}
        for name, value in {**values, "design": design, "style": style, "params": params}.items():
            text = text.replace("{" + name + "}", str(value))
        return text

    @property
    def planning_rules(self) -> str:
        """What the planner must know."""
        return self._fill(_RULES)

    @property
    def layout(self) -> LayoutKind:
        """What the authors of the files must know."""
        return LayoutKind(_GENERATED, self._fill(_WRITING_RULES), python=False)

    def place(self, tasks: Mapping[str, Task]) -> None:
        """Move planned files to where the settings files expect them."""
        for task in tasks.values():
            if task.type == TaskType.CODE_GEN and task.target_path:
                task.target_path = under_src(task.target_path.removeprefix("./"))

    def missing(self, paths: Collection[str]) -> list[str]:
        """Return the files that no Next.js project can do without."""
        return [
            f"no file is {path}, which every Next.js project needs"
            for path in ("src/app/layout.tsx", "src/app/page.tsx")
            if path not in paths
        ]

    def settings(self, files: Mapping[str, str]) -> dict[str, str]:
        """Return the settings files that *files* lack, package.json included."""
        return settings_files(files, self)

    def has_tests(self, files: Collection[str]) -> bool:
        """True when Jest has tests to run."""
        return any(re.search(r"\.(?:test|spec)\.[jt]sx?$", path) for path in files)

    def exports(self, files: Mapping[str, str]) -> str:
        """List what each file exports, for the author of a repair."""
        return "\n".join(
            f"- {path}: {', '.join(sorted(exported_names(text) or ()))}"
            for path, text in files.items()
            if path.endswith(_CODE) and _top(path) == "src"
        )

    def check(self, files: Mapping[str, str], planned: Mapping[str, Task]) -> list[Problem]:
        """Return what does not fit together. Nothing is run."""
        return check_web_files(files, planned, self)

    async def try_out(
        self, probe: ProjectProbePort, files: Mapping[str, str]
    ) -> tuple[list[Problem], ProjectProbeResult | None]:
        """Install, build, start and test the project."""
        whole = {**self.settings(files), **files}
        result = await probe.try_out_web(whole, pages(files), self.has_tests(files))
        if result is None or result.installed is None:
            return [], result
        said = ""
        if not result.installed:
            wrong = lost_packages(result.error, files)
            if wrong:
                return wrong, result
            said = "the packages cannot be installed"
        elif result.built is False:
            wrong = type_errors(result.error, files)
            if wrong:
                return wrong, result
            said = "the project does not build"
        elif result.started is False:
            said = "the server does not show every page"
        elif result.tests_ok is False:
            said = f"tests fail ({result.tests_summary})"
        if not said:
            return [], result
        return [Problem(blame(result.error, files), f"{said}:\n{result.error}")], result

    def verdict(self, probe: ProjectProbeResult | None, whole: bool) -> list[str]:
        """Return no lines of its own: the usual ones fit."""
        return []


_NEXT_VERSIONS = {14: "^14.2.35", 15: "^15.5.31", 16: "^16.5.3"}
_USUAL_NEXT = max(_NEXT_VERSIONS)


def web_stack(description: str) -> WebStack:
    """Return the versions that *description* names, else the current ones."""
    text = description.lower()
    named = re.search(r"\bnext\.?js\s*\(?v?(?:ersion )?(\d+)", text)
    major = int(named[1]) if named else _USUAL_NEXT
    major = min(max(major, min(_NEXT_VERSIONS)), _USUAL_NEXT)
    named = re.search(r"\btailwind(?:\s?css)?\s*v?([34])\b", text)
    return WebStack(major, int(named[1]) if named else (3 if major < 15 else 4))


_CODE = (".ts", ".tsx", ".js", ".jsx", ".mjs")
_ROOTS = {"app", "components", "context", "contexts", "data", "hooks", "lib", "store", "stores"}
_ROOTS |= {"styles", "types", "utils"}

# Files that are written from the finished code, after the tasks.
_GENERATED = frozenset(
    {
        *("package.json", "package-lock.json", "tsconfig.json", "README.md", ".gitignore"),
        *("postcss.config.js", "postcss.config.mjs", "jest.config.js", "jest.config.ts"),
        *("jest.setup.js", "jest.setup.ts", "next-env.d.ts", "components.json"),
        *(".eslintrc.json", "eslint.config.mjs", "Dockerfile"),
    }
)

# Package -> version that works with React 18 and 19. Another package gets its latest
# version: a guessed one may not exist.
_VERSIONS = {
    "@heroicons/react": "^2.1.0",
    "@hookform/resolvers": "^3.9.0",
    "@tanstack/react-query": "^5.0.0",
    "@testing-library/user-event": "^14.5.0",
    "class-variance-authority": "^0.7.0",
    "clsx": "^2.1.0",
    "cmdk": "^1.0.0",
    "date-fns": "^3.6.0",
    "embla-carousel-react": "^8.0.0",
    "framer-motion": "^11.0.0",
    "lucide-react": "^0.460.0",
    "next-themes": "^0.4.0",
    "react-hook-form": "^7.53.0",
    "recharts": "^2.12.0",
    "sonner": "^1.5.0",
    "swr": "^2.2.0",
    "tailwindcss-animate": "^1.0.7",
    "tw-animate-css": "^1.3.0",
    "uuid": "^10.0.0",
    "vaul": "^1.0.0",
    "zod": "^3.23.0",
    "zustand": "^4.5.0",
}
_TYPED_APART = {"js-cookie", "lodash", "react-dom", "uuid"}
# Node's own modules, which are in no package.
_NODE = {"assert", "buffer", "crypto", "events", "fs", "http", "https", "os", "path", "stream"}
_NODE |= {"url", "util", "zlib"}

_COMMENT = re.compile(r"/\*.*?\*/|(?<![:'\"`\w])//[^\n]*", re.S)
_IMPORT = re.compile(
    r"^[ \t]*(?:import|export)\b(?P<type>\s+type\b)?(?P<names>[^'\";()]*?)\bfrom\s*"
    r"['\"](?P<source>[^'\"]+)['\"]"
    r"|^[ \t]*import\s*['\"](?P<bare>[^'\"]+)['\"]"
    r"|\b(?:import|require)\(\s*['\"](?P<call>[^'\"]+)['\"]\s*\)",
    re.M,
)
_CSS_IMPORT = re.compile(r"^\s*@(?:import|plugin)\s+['\"]([^'\"./][^'\"]*)['\"]", re.M)
_EXPORT = re.compile(
    r"^[ \t]*export\s+(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?(?:async\s+)?"
    r"(?:const\s+enum|function\*?|class|const|let|var|type|interface|enum)\s+([\w$]+)",
    re.M,
)
_EXPORT_LIST = re.compile(r"^[ \t]*export\s+(?:type\s+)?\{([^}]*)\}", re.M)
_UNKNOWN_EXPORTS = re.compile(r"^[ \t]*export\s+(?:\*|(?:const|let|var)\s*[\[{])", re.M)
_REMOTE_IMAGE = re.compile(
    r"https?://([\w.-]+)/[^\s'\"`]*\.(?:jpe?g|png|webp|avif)\b"
    r"|https?://(images\.unsplash\.com|picsum\.photos|placehold\.co|via\.placeholder\.com)\b"
)


def is_web(paths: Collection[str]) -> bool:
    """True when these are the files of a Next.js project."""
    return any(path.startswith("src/app/") and path.endswith(_CODE) for path in paths)


def under_src(path: str) -> str:
    """Return where *path* belongs: a planner may leave "src/" out."""
    return f"src/{path}" if PurePosixPath(path).parts[:1] and _top(path) in _ROOTS else path


def _top(path: str) -> str:
    return PurePosixPath(path).parts[0]


# ── The files that are the same for every project ────────────────────────────

_POSTCSS_4 = "module.exports = { plugins: { '@tailwindcss/postcss': {} } };\n"
_JEST_CONFIG = """const nextJest = require('next/jest');

module.exports = nextJest({ dir: './' })({
  testEnvironment: 'jsdom',
  setupFilesAfterEnv: ['<rootDir>/jest.setup.js'],
  moduleNameMapper: { '^@/(.*)$': '<rootDir>/src/$1' },
});
"""


def _tsconfig() -> str:
    settings = json.loads(_SCAFFOLD["tsconfig.json"])
    settings["compilerOptions"]["paths"] = {"@/*": ["./src/*"]}
    # Jest runs the tests and does not need their types.
    settings["exclude"] += ["tests", "**/*.test.ts", "**/*.test.tsx"]
    return json.dumps(settings, indent=2) + "\n"


def settings_files(files: Mapping[str, str], stack: WebStack) -> dict[str, str]:
    """Return the settings files that *files* lack, package.json included."""
    modern = stack.tailwind >= 4
    made = {
        "tsconfig.json": _tsconfig(),
        "postcss.config.js": _POSTCSS_4 if modern else _SCAFFOLD["postcss.config.js"],
        "jest.config.js": _JEST_CONFIG,
        "jest.setup.js": "require('@testing-library/jest-dom');\n",
        ".gitignore": _SCAFFOLD[".gitignore"],
    }
    if not modern and not any(path.startswith("tailwind.config.") for path in files):
        made["tailwind.config.ts"] = _SCAFFOLD["tailwind.config.ts"].replace("'./", "'./src/")
    if not any(path.startswith("next.config.") for path in files):
        made["next.config.js"] = _SCAFFOLD["next.config.js"]
    if "src/app/globals.css" not in files:
        made["src/app/globals.css"] = (
            '@import "tailwindcss";\n' if modern else _SCAFFOLD["app/globals.css"]
        )
    made["package.json"] = package_json(files, stack)
    return made


def package_json(files: Mapping[str, str], stack: WebStack) -> str:
    """Return the manifest: what Next.js needs, and every package that *files* import."""
    manifest = json.loads(_SCAFFOLD["package.json"])
    manifest["scripts"] = {
        "dev": "next dev",
        "build": "next build",
        "start": "next start",
        "typecheck": "tsc --noEmit",
        "test": "jest",
    }
    run, dev = manifest["dependencies"], manifest["devDependencies"]
    del run["framer-motion"]  # only when it is used
    run["next"] = _NEXT_VERSIONS[stack.major]
    run["react"] = run["react-dom"] = f"^{stack.react}.0.0"
    dev["@types/react"] = dev["@types/react-dom"] = f"^{stack.react}.0.0"
    dev |= {"@testing-library/react": "^16.1.0", "@testing-library/dom": "^10.4.0"}
    versions = {**_VERSIONS, "tailwind-merge": "^2.5.0"}
    if stack.tailwind >= 4:
        del dev["autoprefixer"]
        dev |= {"tailwindcss": "^4.1.0", "@tailwindcss/postcss": "^4.1.0"}
        versions["tailwind-merge"] = "^3.0.0"
    for path, text in files.items():
        if path.endswith(".css"):
            sources = _CSS_IMPORT.findall(text)
        elif path.endswith(_CODE):
            sources = [source for source, _ in imports_of(text)]
        else:
            continue
        for source in sources:
            package = _package(source)
            if package and package not in run and package not in dev:
                wanted = dev if _is_test(path) or _top(path) != "src" else run
                wanted[package] = versions.get(package, "latest")
                if package in _TYPED_APART:
                    dev[f"@types/{package}"] = "latest"
    for package in [name for name in dev if name in run]:
        del dev[package]
    manifest["dependencies"] = dict(sorted(run.items()))
    manifest["devDependencies"] = dict(sorted(dev.items()))
    return json.dumps(manifest, indent=2) + "\n"


def _package(source: str) -> str:
    """Return the npm package of an import, or "" for a project file or Node itself."""
    if source.startswith((".", "@/", "/", "~", "#", "node:")):
        return ""
    parts = source.split("/")
    name = "/".join(parts[:2]) if source.startswith("@") else parts[0]
    return "" if name in _NODE else name


def _is_test(path: str) -> bool:
    return _top(path) in ("tests", "__tests__") or ".test." in path or ".spec." in path


def pages(files: Collection[str]) -> list[str]:
    """Return the address of every page without a parameter in it."""
    found = []
    for path in files:
        parts = PurePosixPath(path).parts
        if parts[:2] == ("src", "app") and re.fullmatch(r"page\.[jt]sx?", parts[-1]):
            folders = [p for p in parts[2:-1] if not p.startswith("(")]
            if not any(p[0] in "[@_" for p in folders):
                found.append("/" + "/".join(folders))
    return sorted(set(found))


# ── Checking the files against each other ────────────────────────────────────


def without_comments(text: str) -> str:
    """Return JavaScript or TypeScript code without its comments."""
    return _COMMENT.sub("", text)


def imports_of(text: str) -> Iterator[tuple[str, list[str]]]:
    """Yield (source, imported names) of every import. "default" is the default export."""
    for match in _IMPORT.finditer(without_comments(text)):
        source = match["source"] or match["bare"] or match["call"]
        names: list[str] = []
        clause = match["names"] or ""
        braces = re.search(r"\{([^}]*)\}", clause)
        if braces:
            for part in braces[1].split(","):
                name = re.sub(r"^\s*type\s+", "", part).split(" as ")[0].strip()
                if name:
                    names.append(name)
        outside = re.sub(r"\{[^}]*\}", "", clause).strip(" ,\n\t")
        if outside and "*" not in outside:
            names.append("default")
        yield source, names


def exported_names(text: str) -> set[str] | None:
    """Return what a TypeScript file exports, or None when that cannot be known."""
    code = without_comments(text)
    if _UNKNOWN_EXPORTS.search(code):
        return None
    names = set(_EXPORT.findall(code))
    for listed in _EXPORT_LIST.findall(code):
        for part in filter(str.strip, listed.split(",")):
            names.add(re.sub(r"^\s*type\s+", "", part).split(" as ")[-1].strip())
    if re.search(r"^[ \t]*export\s+default\b", code, re.M):
        names.add("default")
    return names


def _resolve(source: str, importer: str, files: Mapping[str, str]) -> tuple[str, str]:
    """Return (path as written, the file that it means or "")."""
    if source.startswith("@/"):
        base = "src/" + source[2:]
    else:
        base = posixpath.normpath(posixpath.join(posixpath.dirname(importer), source))
    endings = ["", ".ts", ".tsx", ".js", ".jsx", ".json", "/index.ts", "/index.tsx"]
    return base, next((base + end for end in endings if base + end in files), "")


def check_web_files(
    files: Mapping[str, str], planned: Mapping[str, Task], stack: WebStack
) -> list[Problem]:
    """Return what does not fit together. Nothing is run."""
    problems = unwritten(files, planned)
    everything = {**settings_files(files, stack), **files}
    for path, text in files.items():
        if path.endswith(".json"):
            try:
                json.loads(text)
            except ValueError as exc:
                problems.append(Problem(path, f"is no valid JSON: {exc}"))
        if not path.endswith(_CODE):
            continue
        for source, names in imports_of(text):
            if source == "next/font/google":
                problems.append(
                    Problem(
                        path,
                        "uses next/font/google, and the build has no network access. Use a "
                        "font that every computer has",
                    )
                )
            if not source.startswith((".", "@/")):
                continue
            base, target = _resolve(source, path, everything)
            if not target:
                problems.append(
                    Problem(
                        path, f"imports {source}, which is no file of this project", _file(base)
                    )
                )
                continue
            known = exported_names(everything[target]) if target.endswith(_CODE) else None
            lost = [name for name in names if known is not None and name not in known]
            if lost:
                has = ", ".join(sorted(known or ())) or "nothing"
                problems.append(
                    Problem(path, f"imports {', '.join(lost)} from {source}, which exports {has}")
                )
    styles = files.get("src/app/globals.css", "")
    if stack.tailwind >= 4 and "@tailwind " in styles:
        rule = 'uses `@tailwind`, which Tailwind CSS 4 replaced by `@import "tailwindcss";`'
        problems.append(Problem("src/app/globals.css", rule))
    problems += _blocked_images(files)
    return list(dict.fromkeys(problems))


def _file(base: str) -> str:
    """Return the file name to give a missing import."""
    if PurePosixPath(base).suffix in (*_CODE, ".json", ".css"):
        return base
    shown = "components" in base.split("/") or PurePosixPath(base).name[:1].isupper()
    return base + (".tsx" if shown else ".ts")


def _blocked_images(files: Mapping[str, str]) -> list[Problem]:
    """Find images that next/image will not show because their website is not allowed."""
    user = next((p for p, text in files.items() if "next/image" in text and _top(p) == "src"), "")
    if not user:
        return []
    config = next((path for path in files if path.startswith("next.config.")), "")
    allowed = files.get(config, "")
    hosts = {
        host
        for path, text in files.items()
        if _top(path) == "src"
        for pair in _REMOTE_IMAGE.findall(text)
        for host in pair
        if host
    }
    blocked = sorted(host for host in hosts if host not in allowed and "**" not in allowed)
    if not blocked:
        return []
    message = f"images.remotePatterns must allow {', '.join(blocked)}, or the images stay empty"
    return [Problem(config or user, message, "" if config else "next.config.mjs")]


# ── What a failed step says ──────────────────────────────────────────────────

_TYPE_ERROR = re.compile(r"^([\w./@()\[\]-]+\.[jt]sx?)\((\d+),\d+\): error (.+(?:\n  .+)*)", re.M)
_ANY_FRAME = re.compile(r"(?:^|[\s(/])((?:\./)?(?:src|tests)/[\w./@()\[\]-]+\.(?:[jt]sx?|css))")
_LOST_PACKAGE = re.compile(r"'(@?[^'@]+)@[^']*' is not in this registry")


def type_errors(log: str, files: Mapping[str, str]) -> list[Problem]:
    """Return the findings of the TypeScript compiler, one Problem for each file."""
    found: dict[str, list[str]] = {}
    for path, line, message in _TYPE_ERROR.findall(log):
        found.setdefault(path, []).append(f"line {line}: {message[:400]}")
    return [
        Problem(path if path in files else "", "TypeScript: " + "\n  ".join(messages[:8]))
        for path, messages in found.items()
    ]


def blame(log: str, files: Mapping[str, str]) -> str:
    """Return the first project file that *log* names, code before tests."""
    seen = [path.removeprefix("./") for path in _ANY_FRAME.findall(log)]
    known = [path for path in seen if path in files]
    return next((path for path in known if not _is_test(path)), known[0] if known else "")


def lost_packages(log: str, files: Mapping[str, str]) -> list[Problem]:
    """Return the files that import a package which npm does not have."""
    lost = set(_LOST_PACKAGE.findall(log))
    return [
        Problem(path, f"imports {package}, which is no npm package")
        for path, text in files.items()
        if path.endswith(_CODE)
        for package in sorted({_package(source) for source, _ in imports_of(text)} & lost)
    ]
