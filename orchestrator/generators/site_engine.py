"""The orchestrator engine used by every website build, with its training rule applied."""

from __future__ import annotations

from ..budget import Budget
from ..engine import Orchestrator
from ..policy import Policy, PolicySet

_BUDGET_USD = 3.0
_CONCURRENCY = 3


def build_site_engine(*, allow_training_on_output: bool = False) -> Orchestrator:
    """Engine for one site. By default no call may reach a provider that trains on it."""
    engine = Orchestrator(budget=Budget(max_usd=_BUDGET_USD), max_concurrency=_CONCURRENCY)
    if not allow_training_on_output:
        # Website builds call the engine task by task, so no run sets policies for them.
        engine._run_ctx.active_policies = PolicySet(
            global_policies=[Policy(name="no_training", allow_training_on_output=False)]
        )
    return engine
