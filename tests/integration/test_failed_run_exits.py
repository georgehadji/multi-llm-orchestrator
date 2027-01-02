"""A command-line run that fails must let the process exit.

aiosqlite's worker threads are not daemons, so one open connection keeps the
process alive after the error has been printed.
"""

from __future__ import annotations

import argparse
import threading

import pytest

import orchestrator.entrypoints.cli_dispatch as cli
from orchestrator.cache import DiskCache
from orchestrator.engine import Orchestrator
from orchestrator.infrastructure.state import StateManager

pytestmark = pytest.mark.integration

PROJECT = """
project_id: demo
project: Build a small library
criteria: Tests pass
budget_usd: 1.0
policies:
  - name: nobody
    allowed_providers: [openrouter]
    blocked_models: [openrouter/auto]
"""


@pytest.fixture
def engine(tmp_path, monkeypatch):
    """Engines on temporary databases that have both connections open and then fail."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-not-real")
    monkeypatch.setenv("ORCH_UNATTENDED_GUARD", "false")

    def build(budget=None, **_ignored):
        orch = Orchestrator(
            cache=DiskCache(tmp_path / "c.db"),
            state_manager=StateManager(tmp_path / "s.db"),
            budget=budget,
        )

        async def fail(*_a, **_k):
            await orch.cache._get_conn()
            await orch.state_mgr._get_conn()
            raise RuntimeError("the run failed")

        orch._decompose = fail
        orch.dry_run = fail
        orch.run_project_with_tasks = fail
        return orch

    monkeypatch.setattr(cli, "Orchestrator", build)
    return build


def _args(tmp_path, **kwargs):
    values = {
        "budget": 1.0,
        "time": 60,
        "concurrency": 1,
        "project": "Build a small library",
        "criteria": "Tests pass",
        "file": None,
        "output_dir": str(tmp_path / "out"),
        "project_id": "",
        "quiet": True,
        "visualize": "ascii",
        "critical_path": False,
        "verbose": False,
        "tdd_first": False,
        "tdd_quality": "balanced",
        "tdd_max_iterations": 3,
        "tdd_min_coverage": 0.0,
    }
    return argparse.Namespace(**{**values, **kwargs})


async def _left_behind(command, error):
    before = {t for t in threading.enumerate() if not t.daemon}
    with pytest.raises(error):
        await command
    left = {t for t in threading.enumerate() if not t.daemon} - before
    for thread in left:  # a closed connection ends its thread a moment later
        thread.join(timeout=5)
    return [thread for thread in left if thread.is_alive()]


async def test_project_file_refused_by_its_policy(engine, tmp_path):
    path = tmp_path / "p.yaml"
    path.write_text(PROJECT, encoding="utf-8")
    assert not await _left_behind(
        cli._async_file_project(_args(tmp_path, file=str(path))), SystemExit
    )


async def test_visualize_that_fails(engine, tmp_path):
    assert not await _left_behind(cli._async_visualize(_args(tmp_path)), RuntimeError)


async def test_dry_run_that_fails(engine, tmp_path):
    assert not await _left_behind(cli._async_dry_run(_args(tmp_path)), RuntimeError)


async def test_speckit_run_that_fails(engine, tmp_path):
    (tmp_path / "tasks.md").write_text("- [ ] T001 Create the package\n", encoding="utf-8")
    (tmp_path / "spec.md").write_text("# Spec\n", encoding="utf-8")
    (tmp_path / "plan.md").write_text("# Plan\n", encoding="utf-8")
    assert not await _left_behind(
        cli._async_speckit_project(_args(tmp_path, from_speckit=str(tmp_path))), SystemExit
    )
