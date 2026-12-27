"""
ProjectRunner feeds the unattended guard real values
====================================================
run_project read ``self._hitl`` and ``run_state.max_retries``, neither of
which existed, so every non-TTY run reported "retry cap" and "human
checkpoint" as missing. Neither could be fixed by configuration: no knob set
them. The guard must see the real HITL gate and the real retry cap, and stay
fail-closed when no human channel is configured.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, Mock

import pytest

pytestmark = pytest.mark.unit

from orchestrator.application import project_runner as pr
from orchestrator.application.project_runner import ProjectRunner
from orchestrator.application.project_runner_deps import ProjectRunnerCallables, ProjectRunState


class _Stop(Exception):
    pass


def _runner(**extra) -> ProjectRunner:
    callables = ProjectRunnerCallables(
        topological_sort=Mock(),
        topological_levels=Mock(),
        make_state=Mock(),
        determine_final_status=Mock(),
        log_summary=Mock(),
        execute_all=AsyncMock(),
        generate_architecture_rules=AsyncMock(return_value=""),
        analyze_completed_project=AsyncMock(),
        client=Mock(),
    )
    state_mgr = AsyncMock()
    state_mgr.load_project.return_value = None
    return ProjectRunner(
        callables=callables,
        run_state=ProjectRunState(),
        state_mgr=state_mgr,
        budget=Mock(max_usd=1.0, max_time_seconds=60),
        event_bus=Mock(),
        resumption_svc=Mock(),
        dashboard_bridge=Mock(),
        git_bridge=Mock(),
        generator=Mock(),
        meta_v2=Mock(),
        cache=Mock(),
        api_health={},
        **extra,
    )


async def _guard_input(runner: ProjectRunner, monkeypatch):
    seen = []

    def capture(ctx):
        seen.append(ctx)
        raise _Stop

    monkeypatch.setattr(pr.UnattendedGuard, "validate", staticmethod(capture))
    with pytest.raises(_Stop):
        await runner.run_project(project_description="d", success_criteria="c")
    return seen[0]


def _hitl(real: bool) -> Mock:
    return Mock(has_real_channel=Mock(return_value=real))


async def test_guard_sees_the_retry_cap_and_a_real_checkpoint(monkeypatch):
    ctx = await _guard_input(_runner(hitl=_hitl(True), max_retries=2), monkeypatch)

    assert ctx.max_retries == 2
    assert ctx.has_checkpoint is True


async def test_gate_without_a_human_channel_is_not_a_checkpoint(monkeypatch):
    ctx = await _guard_input(_runner(hitl=_hitl(False), max_retries=2), monkeypatch)

    assert ctx.has_checkpoint is False


async def test_nothing_wired_stays_fail_closed(monkeypatch):
    ctx = await _guard_input(_runner(), monkeypatch)

    assert ctx.max_retries is None
    assert ctx.has_checkpoint is False


def test_stage_and_guard_share_one_retry_cap():
    from orchestrator.engine_core.stages.self_consistency import (
        MAX_TASK_ATTEMPTS,
        EnhancedSelfConsistencyStage,
    )

    assert EnhancedSelfConsistencyStage.build_kwargs()["max_attempts"] == MAX_TASK_ATTEMPTS


def test_engine_passes_the_gate_and_cap_to_the_runner():
    from pathlib import Path

    src = (Path(__file__).parents[2] / "orchestrator" / "engine.py").read_text(encoding="utf-8")

    assert "hitl=self._c.hitl" in src
    assert "max_retries=MAX_TASK_ATTEMPTS" in src
