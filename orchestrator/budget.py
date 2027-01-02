"""
Budget — Async budget tracker with atomic reserve pattern
==========================================================
Author: Georgios-Chrysovalantis Chatzivantsidis

The Budget class lives here because it has async behavior (reserve/commit/release
pattern with asyncio.Lock). Pure data models belong in models.py — async behavior
belongs in the application layer.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from .config import BudgetDefaults

# ─────────────────────────────────────────────
# Budget partitioning (soft caps)
# ─────────────────────────────────────────────

BUDGET_PARTITIONS: dict[str, float] = {
    "decomposition": 0.05,
    "generation": 0.45,
    "cross_review": 0.25,
    "evaluation": 0.15,
    "reserve": 0.10,
}


# ─────────────────────────────────────────────
# Spend per task
# ─────────────────────────────────────────────


@dataclass
class SpendMeter:
    """Adds up what is charged to any Budget while ``meter_spend`` is open."""

    usd: float = 0.0


_METER: ContextVar[SpendMeter | None] = ContextVar("spend_meter", default=None)


@contextmanager
def meter_spend() -> Iterator[SpendMeter]:
    """Measure the spend of this block only, also while other tasks run beside it."""
    meter = SpendMeter()
    token = _METER.set(meter)
    try:
        yield meter
    finally:
        _METER.reset(token)


def _add_to_meter(amount: float) -> None:
    meter = _METER.get()
    if meter is not None:
        meter.usd += amount


# ─────────────────────────────────────────────
# Budget — async budget tracker
# ─────────────────────────────────────────────


@dataclass
class Budget:
    """
    Budget tracking with atomic reserve pattern for concurrent execution.

    FIX-001a: Added reserve/commit/release pattern to prevent race conditions
    when multiple concurrent tasks check budget simultaneously.
    """

    max_usd: float = BudgetDefaults.MAX_USD_DEFAULT
    max_time_seconds: float = BudgetDefaults.MAX_TIME_SECONDS_DEFAULT
    spent_usd: float = 0.0
    start_time: float = field(default_factory=time.time)
    # FIX-RESUME-001: Track original start time for elapsed time calculation when resuming
    original_start_time: float = field(default_factory=time.time)
    phase_spent: dict[str, float] = field(
        default_factory=lambda: {
            "decomposition": 0.0,
            "generation": 0.0,
            "cross_review": 0.0,
            "evaluation": 0.0,
            "reserve": 0.0,
        }
    )
    # ── Per-phase token tracking (parallels phase_spent) ────
    phase_tokens: dict[str, dict[str, int]] = field(
        default_factory=lambda: {
            "decomposition": {"input": 0, "output": 0},
            "generation": {"input": 0, "output": 0},
            "cross_review": {"input": 0, "output": 0},
            "evaluation": {"input": 0, "output": 0},
            "reserve": {"input": 0, "output": 0},
        }
    )
    # FIX-001a: Track reserved but not-yet-charged budget
    _reserved_usd: float = field(default=0.0, repr=False)
    # FIX-001a: Async lock for atomic operations (lazy initialized)
    # BUG-001 FIX: Eagerly initialized async lock prevents TOCTOU race
    _lock: asyncio.Lock = field(init=False, repr=False)
    _hold_ended: asyncio.Condition = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """BUG-001 FIX: Initialize eagerly to prevent TOCTOU race on lock creation."""
        self._lock = asyncio.Lock()
        self._hold_ended = asyncio.Condition(self._lock)

    @property
    def remaining_usd(self) -> float:
        """Get remaining budget excluding reserved amounts."""
        return max(0.0, self.max_usd - self.spent_usd - self._reserved_usd)

    @property
    def elapsed_seconds(self) -> float:
        # FIX-RESUME-001: Use original_start_time for elapsed time when resuming
        return time.time() - self.original_start_time

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.max_time_seconds - self.elapsed_seconds)

    @property
    def phase_limits(self) -> dict[str, float]:
        """Return phase budget limits (compatibility with BudgetEnforcer)."""
        return BUDGET_PARTITIONS

    def reset_limits(self, other: Budget) -> None:
        """Start a new run in place with *other*'s limits and nothing spent.

        Stages hold a reference to this object, so a per-run budget must be
        applied here rather than by swapping in a new Budget.
        """
        self.max_usd = other.max_usd
        self.max_time_seconds = other.max_time_seconds
        self.spent_usd = 0.0
        self._reserved_usd = 0.0
        self.restart_clock()
        self.phase_spent = dict.fromkeys(self.phase_spent, 0.0)
        self.phase_tokens = {k: {"input": 0, "output": 0} for k in self.phase_tokens}

    def restart_clock(self) -> None:
        """Count the time limit from now; what was spent stays spent."""
        self.start_time = self.original_start_time = time.time()

    def can_afford(self, estimated_cost: float) -> bool:
        """Check if budget can afford estimated cost (non-atomic, for non-concurrent use)."""
        return self.remaining_usd >= estimated_cost

    def validate_sufficient_for_tasks(
        self, task_count: int, min_cost_per_task: float = 0.15
    ) -> tuple[bool, str]:
        """Validate if budget is sufficient for estimated task count."""
        min_required = task_count * min_cost_per_task
        if self.max_usd < min_required:
            return (
                False,
                f"Budget ${self.max_usd:.2f} insufficient for {task_count} tasks. "
                f"Minimum required: ${min_required:.2f} (${min_cost_per_task:.2f}/task)",
            )
        return True, ""

    def time_remaining(self) -> bool:
        return self.elapsed_seconds < self.max_time_seconds

    def phase_budget(self, phase: str) -> float:
        return self.max_usd * BUDGET_PARTITIONS.get(phase, 0.0)

    def phase_remaining(self, phase: str) -> float:
        return max(0.0, self.phase_budget(phase) - self.phase_spent.get(phase, 0.0))

    async def charge(self, amount: float, phase: str = "generation"):
        """Charge actual spend to budget (thread-safe)."""
        async with self._lock:
            self.spent_usd += amount
            _add_to_meter(amount)
            if phase in self.phase_spent:
                self.phase_spent[phase] += amount

    async def reserve(self, amount: float, wait: bool = False) -> bool:
        """Atomically reserve budget amount. Returns True if succeeded.

        With *wait*, a full budget is refused only when no other call holds a part of
        it: most of a worst-case hold comes back when its call ends. Do not wait while
        holding a reservation yourself.
        """
        if amount < 0:
            raise ValueError("Reservation amount must be non-negative")
        async with self._hold_ended:
            while self.max_usd - self.spent_usd - self._reserved_usd < amount:
                # A millionth of a dollar is rounding, not a hold.
                if not wait or self._reserved_usd < 1e-6 or self.max_usd - self.spent_usd < amount:
                    return False
                await self._hold_ended.wait()
            self._reserved_usd += amount
            return True

    async def commit_reservation(
        self, reserved_amount: float, actual_amount: float, phase: str = "generation"
    ):
        """Convert reservation to actual charge."""
        async with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - reserved_amount)
            self._hold_ended.notify_all()
            self.spent_usd += actual_amount
            _add_to_meter(actual_amount)
            if phase in self.phase_spent:
                self.phase_spent[phase] += actual_amount

    async def release_reservation(self, amount: float):
        """Release unused reservation."""
        async with self._lock:
            self._reserved_usd = max(0.0, self._reserved_usd - amount)
            self._hold_ended.notify_all()

    async def track_tokens(self, phase: str, input_tokens: int, output_tokens: int):
        """Record token consumption for a phase (thread-safe)."""
        async with self._lock:
            if phase in self.phase_tokens:
                self.phase_tokens[phase]["input"] += input_tokens
                self.phase_tokens[phase]["output"] += output_tokens

    @property
    def total_input_tokens(self) -> int:
        """Total input tokens across all phases."""
        return sum(p["input"] for p in self.phase_tokens.values())

    @property
    def total_output_tokens(self) -> int:
        """Total output tokens across all phases."""
        return sum(p["output"] for p in self.phase_tokens.values())

    def to_dict(self) -> dict:
        return {
            "max_usd": self.max_usd,
            "spent_usd": round(self.spent_usd, 4),
            "remaining_usd": round(self.remaining_usd, 4),
            "reserved_usd": round(self._reserved_usd, 4),
            "elapsed_seconds": round(self.elapsed_seconds, 1),
            "remaining_seconds": round(self.remaining_seconds, 1),
            "phase_spent": {k: round(v, 4) for k, v in self.phase_spent.items()},
            "phase_tokens": {
                k: {"input": v["input"], "output": v["output"]}
                for k, v in self.phase_tokens.items()
            },
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
        }


__all__ = ["Budget", "BUDGET_PARTITIONS", "SpendMeter", "meter_spend"]
