"""Keep enough of the budget to write every planned file once.

Reviews and retries make a file better, but a file that was never written makes the whole
project useless. So they may only spend what the unwritten files do not need.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..budget import BUDGET_PARTITIONS

# Later files carry more context than the first ones, so they cost somewhat more.
_MARGIN = 1.25


class WriteReserve:
    """Knows which tasks have no output yet, and what writing one costs in this run."""

    def __init__(self, budget: Any) -> None:
        self._budget = budget
        self._waiting: set[str] = set()
        self._planned = 0
        self._costs: list[float] = []
        self._largest_hold = 0.0

    def plan(self, task_ids: Iterable[str]) -> None:
        """Start a run with these tasks to write."""
        self._waiting = set(task_ids)
        self._planned = len(self._waiting)
        self._costs = []
        self._largest_hold = 0.0

    def wrote(self, task_id: str, cost: float, hold: float) -> None:
        """Note what the first answer of a task cost, and what was held for it."""
        if task_id in self._waiting:
            self._waiting.discard(task_id)
            self._costs.append(cost)
            self._largest_hold = max(self._largest_hold, hold)

    def drop(self, task_id: str) -> None:
        """Forget a task that ended without an answer."""
        self._waiting.discard(task_id)

    @property
    def needed_usd(self) -> float:
        """What the unwritten tasks still need."""
        if not self._waiting:
            return 0.0
        if self._costs:
            each = _MARGIN * sum(self._costs) / len(self._costs)
        else:
            each = self._budget.max_usd * BUDGET_PARTITIONS["generation"] / self._planned
        # A call is only made when its longest possible answer fits in the budget.
        return len(self._waiting) * each + self._largest_hold

    def allows_extra(self) -> bool:
        """True when a review or a retry leaves enough to write the rest."""
        # What running calls hold does not count: most of it comes back.
        left = float(self._budget.max_usd - self._budget.spent_usd)
        return not self._waiting or left > self.needed_usd
