"""Report what a run does, and stream it to the caller of that run."""

from __future__ import annotations

import contextlib
import time
from typing import Any, AsyncIterator, Awaitable

from ..domain.task_outcome import why_stopped
from ..models import Task, TaskResult, TaskStatus
from ..unified_events.core import TaskCompletedEvent, TaskFailedEvent, TaskStartedEvent


async def publish(bus: Any, event: Any) -> None:
    """Publish *event*, unless nobody has started *bus* and it would only pile up."""
    if bus is not None and getattr(bus, "is_running", True):
        await bus.publish(event)


async def with_task_events(
    bus: Any, project_id: str, task: Task, execution: Awaitable[TaskResult]
) -> TaskResult:
    """Await *execution* and publish how *task* started and ended."""
    await publish(bus, TaskStartedEvent(project_id, task.id, task.type.value))
    started = time.monotonic()
    try:
        result = await execution
    except Exception as exc:
        await publish(bus, TaskFailedEvent(project_id, task.id, str(exc) or type(exc).__name__))
        raise
    if result.status == TaskStatus.FAILED:
        await publish(bus, TaskFailedEvent(project_id, task.id, why_stopped(result)))
    else:
        await publish(
            bus,
            TaskCompletedEvent(
                project_id,
                task.id,
                score=result.score,
                cost=result.cost_usd,
                duration_ms=int((time.monotonic() - started) * 1000),
                status=result.status.value,
                iterations=result.iterations,
            ),
        )
    return result


@contextlib.asynccontextmanager
async def forward_events(source: Any, sink: Any) -> AsyncIterator[None]:
    """Publish every event of *source* to *sink* for the duration of the block.

    Starts *source* if nobody has, and leaves it as it was found. Everything
    published inside the block has reached *sink* by the time the block ends.
    Enter it only while no other run uses *source*, or *sink* gets that run too.
    """
    if sink is None or not hasattr(source, "subscribe"):
        yield
        return
    started_here = not source.is_running
    if started_here:
        await source.start()
    await source.drain()  # events from before the block are not for this sink
    source.subscribe(sink.publish)
    try:
        yield
    finally:
        try:
            # stop() handles what is queued as well
            await (source.stop() if started_here else source.drain())
        finally:
            source.unsubscribe(sink.publish)
