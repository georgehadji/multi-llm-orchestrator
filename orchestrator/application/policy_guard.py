"""
PolicyGuard — decides whether the active PolicySet allows a model to be called.

One guard is shared by model selection (which skips refused models) and by the
LLM client (which refuses them), so a call that picks its model some other way
is still checked before anything is sent.
"""

from __future__ import annotations

import contextlib
from contextvars import ContextVar
from typing import Any, Callable, Iterator

from ..domain.model_registry import resolve_retired
from ..models import Model
from ..policy import EnforcementMode
from ..policy_engine import PolicyEngine, PolicyViolationError

# Tasks run concurrently; each asyncio task sees its own value.
_current_task_id: ContextVar[str] = ContextVar("policy_guard_task_id", default="")


class PolicyGuard:
    """Applies the run's policies, including per-task ones, to a model."""

    def __init__(
        self, engine: PolicyEngine, profiles: dict[Any, Any], unrouted: dict[Any, Any] | None = None
    ) -> None:
        self._engine = engine
        self._profiles = profiles
        self._unrouted = unrouted or {}  # models that no task can be given to
        # The engine binds this to the run context, which owns the active PolicySet.
        self.get_policy_set: Callable[[], Any] = lambda: None

    @contextlib.contextmanager
    def for_task(self, task_id: str) -> Iterator[None]:
        """Apply ``PolicySet.node_policies[task_id]`` to calls made in this block."""
        token = _current_task_id.set(task_id)
        try:
            yield
        finally:
            _current_task_id.reset(token)

    def allows(self, model: Any) -> bool:
        """True when every active policy accepts *model*, or what is sent in its place."""
        try:
            model_id, resolved = resolve_retired(model.value, model)
            self.enforce(resolved if resolved.value == model_id else model_id)
        except PolicyViolationError:
            return False
        return True

    def require_permitted_model(self) -> None:
        """Raise PolicyViolationError, with the reason, when no model at all is allowed."""
        if not any(self.allows(model) for model in Model):
            self.enforce(Model.GPT_4O_MINI)

    def forbids_training(self) -> bool:
        """True when an enforced policy of this run or task rules out training on its data."""
        policy_set = self.get_policy_set()
        policies = policy_set.policies_for(_current_task_id.get()) if policy_set is not None else []
        return any(
            not p.allow_training_on_output and p.enforcement_mode != EnforcementMode.MONITOR
            for p in policies
        )

    def enforce(self, model: Any) -> None:
        """Raise PolicyViolationError when an active policy refuses *model*."""
        policy_set = self.get_policy_set()
        task_id = _current_task_id.get()
        policies = policy_set.policies_for(task_id) if policy_set is not None else []
        if not policies:
            return
        profile = self._profiles.get(model) or self._unrouted.get(model)
        if profile is None and all(p.enforcement_mode == EnforcementMode.MONITOR for p in policies):
            return
        if profile is None:
            # Nothing is known about this model, so compliance cannot be shown.
            raise PolicyViolationError(task_id, policies, f"no profile for model '{model}'")
        self._engine.enforce(model, profile, policies, task_id=task_id)
