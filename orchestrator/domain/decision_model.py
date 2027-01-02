"""
The models that answer typed questions, such as yes or no, instead of writing text.

They are not in ``Model``: they have their own OpenRouter address (``/decisions``), so no
task can be routed to them. Each has an endpoint that keeps no data, and every call asks for
that one. Listed 2027-01-02: https://openrouter.ai/api/v1/models?output_modalities=decisions
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DecisionModel:
    """Has ``value``, as ``Model`` has, so that policies can judge it."""

    value: str
    provider: str
    usd_per_1m_input: float  # answers are free


# Both are asked, to compare them on real builds. On 2027-01-02, over three runs of
# scripts/compare_deciders.py (29 planted faults, 212 met requirements per run), the first found
# every fault with 2 false alarms a run; the second found 26 or 27, with 5 or 6.
REQUIREMENT_CHECKERS: tuple[DecisionModel, ...] = (
    DecisionModel("google/gemini-decision-2", "google", 0.10),
    DecisionModel("typesafe/jev-1.16", "typesafe", 0.042),
)
