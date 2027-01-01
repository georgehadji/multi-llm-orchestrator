"""Profiling variant of TaskPipeline."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...engine_core.pipeline import TaskPipeline
from .profiler import NexusScopeProfiler

if TYPE_CHECKING:
    from ...engine_core.pipeline import PipelineContext, PipelineStage


class ProfilingTaskPipeline(TaskPipeline):
    """A TaskPipeline that records a profiling session for each stage."""

    def __init__(self, stages: list[PipelineStage], profiler: NexusScopeProfiler | None = None):
        super().__init__(stages)
        self._profiler = profiler or NexusScopeProfiler()

    async def _run_stage(self, stage: PipelineStage, ctx: PipelineContext) -> PipelineContext:
        async with self._profiler.async_session(f"pipeline.stage.{type(stage).__name__}"):
            return await super()._run_stage(stage, ctx)
