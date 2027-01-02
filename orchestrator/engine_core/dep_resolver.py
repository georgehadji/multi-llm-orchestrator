"""
DependencyResolver — scans Python source files and resolves third-party dependencies.
Author: Georgios-Chrysovalantis Chatzivantsidis

Steps:
1. Recursively find all .py files in output_dir
2. Parse each file with ast.parse() to extract import names
3. Skip stdlib modules (sys.stdlib_module_names) and relative imports
4. Map import names to PyPI package names (domain/pypi_names.py)
5. Write requirements.txt
6. Update pyproject.toml [project.dependencies] if it exists
7. Return ResolveReport
"""

from __future__ import annotations

import ast
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..domain.pypi_names import IMPORT_TO_PYPI, imported_names, requirements_for

logger = logging.getLogger(__name__)


@dataclass
class ResolveReport:
    """Report from DependencyResolver.resolve()."""

    packages: list[str] = field(default_factory=list)
    requirements_path: str = ""
    pyproject_updated: bool = False
    unresolved: list[str] = field(default_factory=list)


class DependencyResolver:
    """
    Scans Python source files for imports and resolves them to PyPI packages.

    Usage:
        resolver = DependencyResolver()
        report = resolver.resolve(output_dir)
    """

    def resolve(self, output_dir: Path) -> ResolveReport:
        """
        Scan output_dir for dependencies and write them down.

        Nothing is installed here: a generated package.json can hold commands that
        ``npm install`` runs. AppVerifier installs the libraries in Docker.

        Returns ResolveReport.
        """
        output_dir = Path(output_dir)
        report = ResolveReport()

        # ── Python ───────────────────────────────────────────────────────────
        sources: dict[str, str] = {}
        for py_file in sorted(output_dir.rglob("*.py")):
            try:
                sources[str(py_file)] = py_file.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                logger.warning("Could not read %s: %s", py_file, exc)

        # An import that resolves to one of the app's own files is not a PyPI
        # distribution. Emitting it would put an attacker-registrable name into
        # the delivered requirements.txt, so local names are left out.
        local = {p.stem for p in output_dir.rglob("*.py")}
        local |= {p.parent.name for p in output_dir.rglob("*.py") if p.parent != output_dir}

        specifiers = requirements_for(sources, local)
        names = set().union(*(imported_names(text) for text in sources.values())) - local
        report.packages = sorted(
            n for n in names if n not in sys.stdlib_module_names and not n.startswith("_")
        )
        report.unresolved = [n for n in report.packages if n not in IMPORT_TO_PYPI]

        # Write requirements.txt with versioned specifiers
        req_path = output_dir / "requirements.txt"
        req_path.write_text(
            "\n".join(specifiers) + ("\n" if specifiers else ""),
            encoding="utf-8",
        )
        report.requirements_path = str(req_path)
        logger.debug("Wrote requirements.txt with %d packages", len(specifiers))

        # Update pyproject.toml if it exists
        pyproject_path = output_dir / "pyproject.toml"
        if pyproject_path.exists():
            report.pyproject_updated = self._update_pyproject(pyproject_path, specifiers)

        return report

    def _update_pyproject(self, pyproject_path: Path, specifiers: list[str]) -> bool:
        """
        Update [project.dependencies] in pyproject.toml with detected packages.

        Simple regex-based replacement — only updates the dependencies list.
        Returns True if the file was modified.
        """
        try:
            content = pyproject_path.read_text(encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not read pyproject.toml: %s", exc)
            return False

        if not specifiers:
            return False

        # Build new dependencies list
        deps_lines = "\n".join(f'    "{pkg}",' for pkg in specifiers)
        new_deps_block = f"dependencies = [\n{deps_lines}\n]"

        # Replace existing dependencies = [...] block
        import re  # noqa: PLC0415 — local import to avoid top-level dependency

        # Other sections may have a list of the same name.
        project = re.search(r"^[ \t]*\[project\]", content, re.MULTILINE)
        start = project.end() if project else 0
        # Strings and comments are matched whole: the "]" in "uvicorn[standard]" ends nothing.
        pattern = re.compile(
            r"""^[ \t]*dependencies\s*=\s*"""
            r"""\[(?:[^\]"'#]|"(?:\\.|[^"\\\n])*"|'[^'\n]*'|#[^\n]*\n)*\]""",
            re.MULTILINE,
        )
        next_section = re.compile(r"^[ \t]*\[[\w.-]", re.MULTILINE).search(content, start)
        end = next_section.start() if project and next_section else len(content)
        if match := pattern.search(content, start, end):
            new_content = content[: match.start()] + new_deps_block + content[match.end() :]
            if new_content != content:
                pyproject_path.write_text(new_content, encoding="utf-8")
                logger.debug("Updated pyproject.toml dependencies")
                return True
        return False
