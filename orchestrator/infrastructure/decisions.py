"""Calls OpenRouter's Decisions API: typed questions about some content, typed answers."""

from __future__ import annotations

from typing import Any

import httpx

from ..constants import OPENROUTER_API_BASE
from ..domain.decision_model import DECISION_MODEL

DECISIONS_URL = f"{OPENROUTER_API_BASE}/decisions"
TIMEOUT_SECONDS = 30.0


async def ask(api_key: str, state: dict[str, Any], questions: dict[str, Any]) -> dict[str, Any]:
    """Return the API's reply: ``answers`` by question name, and ``usage``.

    Always asks for an endpoint that keeps nothing and does not train, whatever the policy.
    """
    body = {
        "model": DECISION_MODEL.value,
        "state": state,
        "questions": questions,
        "provider": {"data_collection": "deny", "zdr": True},
    }
    async with httpx.AsyncClient(timeout=TIMEOUT_SECONDS) as http:
        response = await http.post(
            DECISIONS_URL, json=body, headers={"Authorization": f"Bearer {api_key}"}
        )
    response.raise_for_status()
    reply: dict[str, Any] = response.json()
    return reply
