"""
DependencyResolver — scans Python source files and resolves third-party dependencies.
Author: Georgios-Chrysovalantis Chatzivantsidis

Steps:
1. Recursively find all .py files in output_dir
2. Parse each file with ast.parse() to extract import names
3. Skip stdlib modules (sys.stdlib_module_names) and relative imports
4. Map import names to PyPI package names using _IMPORT_TO_PYPI
5. Write requirements.txt
6. Update pyproject.toml [project.dependencies] if it exists
7. Return ResolveReport
"""

from __future__ import annotations

import ast
import logging
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..domain.pypi_names import IMPORT_TO_PYPI as _IMPORT_TO_PYPI

logger = logging.getLogger(__name__)

# stdlib modules set — available in Python 3.10+
_STDLIB: frozenset[str] = frozenset(getattr(sys, "stdlib_module_names", frozenset()))


@dataclass
class ResolveReport:
    """Report from DependencyResolver.resolve()."""

    packages: list[str] = field(default_factory=list)
    requirements_path: str = ""
    pyproject_updated: bool = False
    unresolved: list[str] = field(default_factory=list)
    npm_install_ok: bool = False
    npm_install_skipped: bool = True  # True when package.json not present


class DependencyResolver:
    """
    Scans Python source files for imports and resolves them to PyPI packages.

    Usage:
        resolver = DependencyResolver()
        report = resolver.resolve(output_dir)
    """

    def resolve(self, output_dir: Path) -> ResolveReport:
        """
        Scan output_dir for dependencies and install them.

        Detection order:
        1. ``package.json`` exists → ``npm install --legacy-peer-deps``
        2. ``requirements.txt`` / ``pyproject.toml`` exists → pip install
        3. Both → run both

        Returns ResolveReport.
        """
        output_dir = Path(output_dir)
        report = ResolveReport()

        # ── npm ──────────────────────────────────────────────────────────────
        package_json = output_dir / "package.json"
        if package_json.exists():
            report.npm_install_skipped = False
            result = subprocess.run(
                # On Windows npm is npm.cmd, which subprocess only finds by full path.
                [shutil.which("npm") or "npm", "install", "--legacy-peer-deps"],
                capture_output=True,
                text=True,
                cwd=str(output_dir),
            )
            if result.returncode == 0:
                report.npm_install_ok = True
                logger.debug("npm install succeeded")
            else:
                report.npm_install_ok = False
                logger.warning("npm install failed: %s", result.stderr[:200])

        # ── Python ───────────────────────────────────────────────────────────
        # Collect all third-party import names (plain, top-level)
        raw_imports: set[str] = set()
        for py_file in sorted(output_dir.rglob("*.py")):
            self._scan_file(py_file, raw_imports)

        # An import that resolves to one of the app's own files is not a PyPI
        # distribution. Emitting it would put an attacker-registrable name into
        # the delivered requirements.txt, so drop local names before mapping.
        raw_imports -= {p.stem for p in output_dir.rglob("*.py")}
        raw_imports -= {p.parent.name for p in output_dir.rglob("__init__.py")}

        # report.packages holds the plain (deduplicated) import/package names
        report.packages = sorted(raw_imports)

        # Build versioned specifiers for requirements.txt
        specifiers: list[str] = []
        unresolved: list[str] = []
        for imp in report.packages:
            if imp in _IMPORT_TO_PYPI:
                specifiers.append(_IMPORT_TO_PYPI[imp])
            else:
                # Use the import name directly as PyPI name (best guess)
                specifiers.append(imp)
                unresolved.append(imp)
                logger.debug("No PyPI mapping for '%s'; using import name as package name", imp)

        report.unresolved = sorted(unresolved)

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

    def _scan_file(self, py_file: Path, raw_imports: set[str]) -> None:
        """Parse a .py file and add third-party import names to raw_imports."""
        try:
            source = py_file.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=str(py_file))
        except (OSError, SyntaxError) as exc:
            logger.warning("Could not parse %s: %s", py_file, exc)
            return

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top_level = alias.name.split(".")[0]
                    if self._is_third_party(top_level):
                        raw_imports.add(top_level)
            elif isinstance(node, ast.ImportFrom):
                # Skip relative imports (level > 0)
                if (node.level or 0) > 0:
                    continue
                if node.module:
                    top_level = node.module.split(".")[0]
                    if self._is_third_party(top_level):
                        raw_imports.add(top_level)

    def _is_third_party(self, module_name: str) -> bool:
        """Return True if module_name is not in stdlib and not a private name."""
        if not module_name or module_name.startswith("_"):
            return False
        if module_name in _STDLIB:
            return False
        # Skip common internal package names
        return module_name not in {
            "src",
            "tests",
            "orchestrator",
            "config",
            "utils",
            "models",
            "app",
        }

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
