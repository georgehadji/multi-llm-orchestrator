"""BudgetedClient — LLM client wrapper that settles every call against the run budget."""

from __future__ import annotations

from typing import Any

from ..domain.exceptions import BudgetExceededError
from ..domain.ports import LLMClient
from ..domain.reasoning_room import with_reasoning_room
from ..models import estimate_cost


class BudgetedClient:
    """For collaborators that call the client directly and never see the Budget."""

    def __init__(self, client: LLMClient, budget: Any, phase: str) -> None:
        self._client = client
        self._budget = budget
        self._phase = phase

    async def call(
        self,
        model: Any,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> Any:
        """Reserve the worst-case cost, call, then commit the real cost.

        Same signature and defaults as ``UnifiedClient.call``. Raises
        BudgetExceededError, before anything is sent, when the estimate does not fit.
        """
        longest = with_reasoning_room(getattr(model, "value", str(model)), max_tokens)
        reserved = estimate_cost(model, (len(prompt) + len(system or "")) // 4, longest)
        if not await self._budget.reserve(reserved, wait=True):
            raise BudgetExceededError(self._budget.spent_usd, self._budget.max_usd)
        try:
            response = await self._client.call(
                model,
                prompt,
                system=system,
                max_tokens=max_tokens,
                temperature=temperature,
                **kwargs,
            )
        except BaseException:  # a cancelled call must give its hold back too
            await self._budget.release_reservation(reserved)
            raise
        cost = getattr(response, "cost_usd", 0.0) or 0.0
        await self._budget.commit_reservation(reserved, cost, self._phase)
        return response
