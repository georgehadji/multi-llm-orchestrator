"""Tests-first step: write a Python task's tests before its code, then run them.

GenerateStage asks this service for tests, shows them to the model that writes
the code, and hands the answer back to be run in the sandbox and repaired.
"""

from __future__ import annotations

import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Callable

from ...budget import Budget
from ...cost_optimization import get_optimization_config
from ...domain.ports import LLMClient
from ...models import Model, Task, TaskType
from ...tdd_config import get_tdd_profile
from ...testing.first_generator import TestExecutionResult, TestFirstGenerator, TestSpec
from ..budgeted_client import BudgetedClient
from ..project_layout import in_plan

logger = logging.getLogger("orchestrator.application.testing.tests_first")


@dataclass
class TestedCode:
    """Code after its tests ran; ``code`` is None when no repair replaced it."""

    __test__ = False

    result: TestExecutionResult
    code: str | None = None


class TestsFirstService:
    """Writes tests, runs them and repairs the code, within budget and policies."""

    def __init__(
        self,
        client: LLMClient,
        budget: Budget,
        selector: Any,
        build_tools: Callable[[], tuple[Any, Any]],
    ) -> None:
        """``build_tools`` returns (sandbox, suite tools); it runs once, when first needed."""
        self._client = BudgetedClient(client, budget, "generation")
        self._selector = selector
        self._build_tools = build_tools
        self._generator: TestFirstGenerator | None = None
        self._unavailable = False

    def applies_to(self, task: Task) -> bool:
        """True for Python source files, when the run has tests-first switched on."""
        if not get_optimization_config().enable_tdd_first or task.type != TaskType.CODE_GEN:
            return False
        if in_plan(task):
            # Its tests are files of the plan. They run with the whole project, since a
            # file that imports other files of the project cannot be tested alone.
            return False
        path = PurePosixPath((task.target_path or "").replace("\\", "/"))
        if path.name:
            is_test = path.name.startswith(("test_", "conftest")) or path.stem.endswith("_test")
            return path.suffix == ".py" and not is_test
        return (task.target_language or "").lower() == "python"

    async def write_tests(self, task: Task, context: str, model: Model) -> TestSpec | None:
        """Tests for *task*, or None when it gets none. *model* is the task's own model."""
        if not self.applies_to(task) or not await self._ready():
            return None
        assert self._generator is not None
        tier = get_optimization_config().tdd_quality_tier
        preferred = Model(get_tdd_profile(tier).get_model("test_generation", tier))
        if self._selector.allows(preferred) and self._selector.is_healthy(preferred):
            model = preferred
        spec = await self._generator.write_tests(task, context, model)
        if spec is None:
            logger.warning("%s: no usable tests were written; generating without them", task.id)
        return spec

    async def run_tests(
        self, task: Task, spec: TestSpec, answer: str, model: Model, *, repair: bool
    ) -> TestedCode:
        """Run *spec* against *answer*; with *repair*, let *model* fix what fails."""
        assert self._generator is not None
        self._generator.max_test_iterations = get_optimization_config().tdd_max_iterations
        code, result = await self._generator.check(task, spec, answer, model, repair=repair)
        if result.tests_run == 0:
            logger.warning(
                "%s: the tests could not run (%s); the code is judged by review only",
                task.id,
                result.errors[0][:200] if result.errors else "no tests found",
            )
        else:
            logger.info("%s: %d of %d tests passed", task.id, result.tests_passed, result.tests_run)
        return TestedCode(result, code)

    async def _ready(self) -> bool:
        """Build the sandbox once, and check it can run pytest before paying for tests."""
        if self._generator is None and not self._unavailable:
            try:
                sandbox, suite_tools = self._build_tools()
                with tempfile.TemporaryDirectory() as cwd:
                    exit_code, _, error = await sandbox.exec(
                        ["python", "-m", "pytest", "--version"], cwd=Path(cwd), timeout_s=60
                    )
                if exit_code != 0:
                    raise RuntimeError(error.strip() or f"exit code {exit_code}")
                self._generator = TestFirstGenerator(
                    client=self._client, sandbox=sandbox, suite_tools=suite_tools
                )
            except Exception as exc:
                self._unavailable = True
                logger.warning(
                    "Tests-first is skipped for this run: it only runs in Docker, with an image "
                    "that has pytest (%s). Build docker/sandbox.Dockerfile and name the "
                    "result in ORCH_SANDBOX_IMAGE.",
                    exc,
                )
        return self._generator is not None
