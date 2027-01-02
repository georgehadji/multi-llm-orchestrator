"""
Default budget and call limits, and the USE_* OpenRouter switches.

Every value here has a reader. Settings that come from ORCH_* variables are in
``crosscutting/config.py``. No dependencies, so any module can import this.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


class Timeout:
    """Timeout values in seconds."""

    API_CALL_LONG: float = 120.0


class TokenLimits:
    """Token limits for LLM calls."""

    CODE_STANDARD: int = 4096


class BudgetDefaults:
    """What a run may use when the person sets no limit."""

    MAX_USD_DEFAULT: float = 8.0
    MAX_TIME_SECONDS_DEFAULT: float = 5400.0  # 90 minutes


@dataclass(frozen=True)
class OpenRouterOptimizations:
    USE_JSON_SCHEMA_RESPONSES: bool = False
    USE_MODEL_VARIANTS: bool = False
    USE_NATIVE_FALLBACKS: bool = False
    USE_PROVIDER_SORTING: bool = False
    USE_STREAMING: bool = False
    USE_EMBEDDING_CACHE: bool = False
    # OpenRouter "response-healing" plugin: server-side repair of malformed JSON
    # (missing brackets, trailing commas, markdown fences) for non-streaming
    # structured-output requests. Does NOT fix max_tokens truncation.
    USE_RESPONSE_HEALING: bool = False

    @classmethod
    def from_env(cls):
        return cls(
            USE_JSON_SCHEMA_RESPONSES=os.getenv("USE_JSON_SCHEMA_RESPONSES", "false").lower()
            == "true",
            USE_MODEL_VARIANTS=os.getenv("USE_MODEL_VARIANTS", "false").lower() == "true",
            USE_NATIVE_FALLBACKS=os.getenv("USE_NATIVE_FALLBACKS", "false").lower() == "true",
            USE_PROVIDER_SORTING=os.getenv("USE_PROVIDER_SORTING", "false").lower() == "true",
            USE_STREAMING=os.getenv("USE_STREAMING", "false").lower() == "true",
            USE_EMBEDDING_CACHE=os.getenv("USE_EMBEDDING_CACHE", "false").lower() == "true",
            USE_RESPONSE_HEALING=os.getenv("USE_RESPONSE_HEALING", "false").lower() == "true",
        )


OPENROUTER_OPTS = OpenRouterOptimizations.from_env()
