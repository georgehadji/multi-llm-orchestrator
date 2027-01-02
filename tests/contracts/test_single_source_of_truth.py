"""Each shared fact has one owner (docs/SINGLE_SOURCE_OF_TRUTH.md).

These checks fail when a second copy of a fact appears, or when a derived file
stops matching the file it comes from.
"""

from __future__ import annotations

import ast
import importlib
import json
import re
from collections import defaultdict
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from orchestrator.crosscutting.toml_compat import tomllib

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / "orchestrator"


def _sources() -> dict[str, str]:
    return {
        p.relative_to(PACKAGE).as_posix(): p.read_text(encoding="utf-8-sig")
        for p in PACKAGE.rglob("*.py")
    }


SOURCES = _sources()
TREES = {name: ast.parse(text) for name, text in SOURCES.items()}


def _strings(tree: ast.Module) -> list[str]:
    """String literals, without docstrings."""
    docs = {
        id(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
    }
    return [
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs
    ]


@pytest.mark.parametrize(
    ("literal", "owner"),
    [
        (".orchestrator_cache", "crosscutting/paths.py"),
        ("ORCH_CACHE_HOME", "crosscutting/paths.py"),
        ("https://openrouter.ai/api/v1", "constants.py"),
    ],
)
def test_literal_appears_only_in_its_owner(literal: str, owner: str) -> None:
    found = {name for name, tree in TREES.items() if any(literal in s for s in _strings(tree))}
    assert found == {owner}


def test_no_class_or_function_is_copied_between_modules() -> None:
    """Identical definitions of four lines or more must be imported, not repeated."""
    seen: dict[str, list[str]] = defaultdict(list)
    for name, tree in TREES.items():
        for node in tree.body:
            if (
                isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                and node.end_lineno - node.lineno >= 4
            ):
                seen[ast.dump(node)].append(f"{name}:{node.name}")
    copies = sorted(places for places in seen.values() if len(places) > 1)
    assert not copies, f"Import one of these instead of repeating it: {copies}"


@pytest.mark.parametrize("module", ["constants.py", "config.py"])
def test_every_shared_constant_has_a_reader(module: str) -> None:
    """A central value that nothing reads is a second copy of the one in use."""
    names: list[str] = []
    for node in TREES[module].body:
        if isinstance(node, ast.Assign):
            names += [t.id for t in node.targets if isinstance(t, ast.Name)]
        elif isinstance(node, ast.ClassDef) and node.name != "OpenRouterOptimizations":
            names += [
                f"{node.name}.{s.target.id}"
                for s in node.body
                if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)
            ]
    others = "\n".join(text for name, text in SOURCES.items() if name != module)
    unread = [n for n in names if not re.search(rf"\b{re.escape(n)}\b", others)]
    assert not unread, f"Nothing reads these values from {module}: {unread}"


def test_task_factory_follows_the_config_files() -> None:
    from orchestrator.constants import DEFAULT_MAX_TOKENS
    from orchestrator.domain.task_factory import TaskFactory
    from orchestrator.models import TaskType

    limits = json.loads((PACKAGE / "config" / "limits.json").read_text(encoding="utf-8"))
    thresholds = json.loads((PACKAGE / "config" / "thresholds.json").read_text(encoding="utf-8"))
    for task_type in TaskType:
        if task_type.value not in limits:
            continue
        task = TaskFactory.create("t", task_type, "p")
        assert task.acceptance_threshold == thresholds[task_type.value]
        assert task.max_output_tokens == max(limits[task_type.value], DEFAULT_MAX_TOKENS)


def test_budget_defaults_are_shared() -> None:
    from orchestrator.budget import Budget
    from orchestrator.config import BudgetDefaults

    assert Budget().max_usd == BudgetDefaults.MAX_USD_DEFAULT
    assert Budget().max_time_seconds == BudgetDefaults.MAX_TIME_SECONDS_DEFAULT


def test_cache_home_moves_every_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from orchestrator.infrastructure.cache_optimizer import CacheConfig
    from orchestrator.infrastructure.path_provider import CachePathProvider
    from orchestrator.infrastructure.snapshot_store import default_snapshot_dir

    monkeypatch.setenv("ORCH_CACHE_HOME", str(tmp_path))
    assert CachePathProvider().state_db == tmp_path / "state.db"
    assert CacheConfig().l2_db_path == tmp_path / "cache_l2.db"
    assert Path(default_snapshot_dir()) == tmp_path / "snapshots"


@pytest.mark.parametrize(
    ("root", "canonical", "symbol"),
    [
        ("app_detector", "appbuilder.detector", "AppDetector"),
        ("app_store_assets", "appbuilder.store_assets", "AppStoreAssets"),
        ("app_store_validator", "appbuilder.store_validator", "AppStoreValidator"),
        ("ara_integration", "reasoning.ara_integration", "ARAPipelineIntegration"),
        ("cache_optimizer", "infrastructure.cache_optimizer", "get_cache_optimizer"),
        ("command_center_integration", "commands.integration", "CommandCenterIntegration"),
        ("command_center_server", "commands.server", "CommandCenterServer"),
        ("git_sync", "vcs.sync", "TwoWayGitSync"),
        ("website_generator", "generators.website_generator", "WebsiteGenerator"),
    ],
)
def test_both_import_paths_give_the_same_object(root: str, canonical: str, symbol: str) -> None:
    a = importlib.import_module(f"orchestrator.{root}")
    b = importlib.import_module(f"orchestrator.{canonical}")
    assert getattr(a, symbol) is getattr(b, symbol)


def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


@pytest.mark.parametrize(
    ("lock", "extras"),
    [("requirements.txt", []), ("requirements-dev.txt", ["dev", "security", "ide"])],
)
def test_lock_files_match_pyproject(lock: str, extras: list[str]) -> None:
    project = _pyproject()
    declared = list(project["dependencies"])
    for extra in extras:
        declared += project["optional-dependencies"][extra]
    pins: dict[str, list[str]] = defaultdict(list)
    for line in (ROOT / lock).read_text(encoding="utf-8").splitlines():
        if line and not line.lstrip().startswith("#"):
            req = Requirement(line)
            pins[canonicalize_name(req.name)].append(next(iter(req.specifier)).version)
    for item in declared:
        req = Requirement(item)
        versions = pins[canonicalize_name(req.name)]
        assert versions, f"{lock} lacks {req.name}; regenerate it (command in its header)"
        assert all(req.specifier.contains(v) for v in versions), f"{lock}: {req.name} {versions}"


def test_ci_formats_with_the_declared_black_version() -> None:
    dev = _pyproject()["optional-dependencies"]["dev"]
    declared = next(r for r in dev if r.startswith("black"))
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert f'"{declared}"' in workflow
