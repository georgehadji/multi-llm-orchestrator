import asyncio
import json
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletion

from ..domain.billing import billed_cost
from ..domain.decision_model import DecisionModel
from ..domain.model_registry import resolve_retired
from ..domain.no_train_models import no_training_request
from ..domain.reasoning_room import (
    with_reasoning_effort,
    with_reasoning_room,
    with_reasoning_time,
)
from ..domain.services.config_services import CostService
from ..log_config import get_logger
from ..models import ROUTING_TABLE, Model, Provider, TaskType, get_provider
from ..constants import OPENROUTER_API_BASE, OPENROUTER_MODELS_URL

if TYPE_CHECKING:
    from instructor.client import AsyncInstructor

logger = get_logger(__name__)

# Constants
_REQUEST_TIMEOUT_SECONDS = 300
_MAX_RETRIES = 3
_OPENROUTER_BASE_URL = f"{OPENROUTER_API_BASE}/"
_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
_OPENAI_BASE_URL = "https://api.openai.com/v1"

# Caching for API clients
_CLIENT_CACHE: dict[str, "AsyncInstructor[AsyncOpenAI]"] = {}

# ----------------------------------------------------------------
# Data Structures
# ----------------------------------------------------------------


@dataclass
class APIResponse:
    """Standardised API response with structured data."""

    text: str
    model: Model
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cached: bool = False
    raw_response: ChatCompletion | None = None

    def __init__(
        self,
        text: str,
        model: Model,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
        latency_ms: float = 0.0,
        cached: bool = False,
        raw_response: ChatCompletion | None = None,
        **kwargs: Any,
    ):
        self.text = text
        self.model = model

        # Handle new field name aliases if passed as kwargs
        self.input_tokens = kwargs.get("prompt_tokens", input_tokens)
        self.output_tokens = kwargs.get("completion_tokens", output_tokens)

        # Handle cost vs cost_usd
        if "cost" in kwargs:
            self.cost_usd = kwargs["cost"] or 0.0
        else:
            self.cost_usd = cost_usd

        # Handle latency vs latency_ms
        if "latency" in kwargs:
            # If latency is passed in seconds, convert to ms
            self.latency_ms = (
                kwargs["latency"] * 1000.0
                if kwargs["latency"] and kwargs["latency"] < 500
                else (kwargs["latency"] or 0.0)
            )
        else:
            self.latency_ms = latency_ms

        self.cached = kwargs.get("cached", cached)
        self.raw_response = kwargs.get("raw_response", raw_response)

    @property
    def cost(self) -> float:
        return self.cost_usd

    @property
    def latency(self) -> float:
        return self.latency_ms / 1000.0

    @property
    def prompt_tokens(self) -> int:
        return self.input_tokens

    @property
    def completion_tokens(self) -> int:
        return self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        """Convert response to a dictionary for serialization."""
        return {
            "text": self.text,
            "model": self.model.value if hasattr(self.model, "value") else str(self.model),
            "cost": self.cost,
            "latency": self.latency,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": self.cost_usd,
            "latency_ms": self.latency_ms,
            "cached": self.cached,
        }


# ----------------------------------------------------------------
# Exceptions
# ----------------------------------------------------------------


class AuthenticationError(Exception):
    """Raised for API key authentication failures."""


# ----------------------------------------------------------------
# Unified API Client
# ----------------------------------------------------------------


class UnifiedClient:
    """
    Unified, health-aware client for multiple LLM providers via OpenRouter.

    Without an OpenRouter key, only the vendors whose own key is set can be
    reached: OpenAI and DeepSeek. ``is_available`` says which models those are.

    Handles:
    - API key management
    - Automatic retries on transient errors
    - Cost and latency tracking
    - Standardised `APIResponse` object
    - Structured outputs via `instructor`
    """

    _default_client: "AsyncInstructor[AsyncOpenAI] | None" = None

    @staticmethod
    def _instructor_mode() -> Any:
        """Resolve instructor JSON mode lazily.

        ``instructor`` costs ~30s to import cold on Windows; deferring keeps
        `import orchestrator` (and CLI startup) fast for paths that never
        create a client.
        """
        import instructor

        return instructor.Mode.JSON

    def __init__(
        self,
        cost_service: CostService | None = None,
        openrouter_api_key: str | None = None,
        deepseek_api_key: str | None = None,
        openai_api_key: str | None = None,
        cache: Any = None,
        max_concurrency: int | None = None,
        telemetry: Any = None,
        **kwargs: Any,
    ):
        """
        Initialize the unified client.

        Args:
            cost_service: Service for tracking API costs.
            openrouter_api_key: OpenRouter API key. If not provided, it's
                                read from the OPENROUTER_API_KEY env var.
            deepseek_api_key: DeepSeek API key. If not provided, it's read from
                              the DEEPSEEK_API_KEY env var.
            openai_api_key: OpenAI API key. If not provided, it's read from the
                            OPENAI_API_KEY env var. Used only without an
                            OpenRouter key.
            telemetry: Optional TelemetryPort-compatible collector. If provided,
                       every call() invocation automatically records latency,
                       cost, and success/failure metrics.
        """
        if cost_service is None:
            from ..domain.services.config_services import CostService
            from .adapters.config_adapter import JsonConfigAdapter

            cost_service = CostService(JsonConfigAdapter())

        self._cost_service = cost_service
        self._telemetry = telemetry  # TelemetryPort-compatible, or None
        # OpenRouter feature flags (response-healing etc.); read once from env.
        from ..config import OpenRouterOptimizations

        self._or_opts = OpenRouterOptimizations.from_env()
        self._openrouter_api_key = openrouter_api_key or os.environ.get("OPENROUTER_API_KEY")
        self._deepseek_api_key = deepseek_api_key or os.environ.get("DEEPSEEK_API_KEY")
        self._openai_api_key = openai_api_key or os.environ.get("OPENAI_API_KEY")
        self._api_key = self._openrouter_api_key
        if not (self._openrouter_api_key or self._deepseek_api_key or self._openai_api_key):
            raise AuthenticationError(
                "LLM API key not found. Set the OPENROUTER_API_KEY (all models), "
                "OPENAI_API_KEY or DEEPSEEK_API_KEY environment variable."
            )

        # Per-provider clients, lazily initialized. Instance-scoped, so close()
        # only ever clears THIS instance's cache.
        self._provider_clients: dict[Provider, "AsyncInstructor[AsyncOpenAI]"] = {}

        # Set up disk cache for compatibility
        from ..cache import DiskCache

        self.cache = cache or DiskCache()

        # Raises when the active policies refuse a model; bound by the container.
        self.enforce_policy: Any = None
        self.policy_allows: Callable[[Model], bool] = lambda model: True
        # Says whether the active policies forbid training; bound by the container.
        self.forbids_training: Callable[[], bool] = lambda: False

        # One breaker per model: a failing model must not block the others.
        from ..circuit_breaker import CircuitBreakerRegistry

        self.circuit_breakers = kwargs.get("circuit_breakers") or CircuitBreakerRegistry(
            failure_threshold=5,
            reset_timeout=60.0,
            success_threshold=2,
        )

    async def close(self) -> None:
        """Close all cached HTTP clients and release connection pools."""
        clients = list(self._provider_clients.values())
        if self._default_client is not None:
            clients.append(self._default_client)

        for client in clients:
            try:
                # instructor wraps AsyncOpenAI; close the underlying client.
                await client.client.close()
            except Exception:
                logger.warning("Failed to close LLM client", exc_info=True)

        self._provider_clients.clear()
        self._default_client = None

    def _init_clients(self) -> None:
        """Shim to support legacy mock-based tests."""
        pass

    def _resolve_model_enum(self, model_str: str) -> Model:
        """Resolve a model string to a Model enum, falling back to GPT_4O_MINI."""
        from ..models import Model as _Model

        for m in _Model:
            if m.value == model_str or m.name == model_str:
                return m
        try:
            return _Model(model_str)
        except ValueError:
            fallback = getattr(_Model, "GPT_4O_MINI", None)
            if fallback is None:
                fallback = list(_Model)[0]
            logger.warning("Unknown model %r; falling back to %s", model_str, fallback.value)
            return fallback

    def is_available(self, model: Model) -> bool:
        """True when one of the configured keys can reach *model*, or its replacement."""
        if self._openrouter_api_key:
            return get_provider(model) == "openrouter" or "/" in model.value
        model_id, model = resolve_retired(model.value, model)
        if get_provider(model) == "deepseek":
            return self._may_use_deepseek_direct()
        return self._uses_openai_direct(model_id)

    def allows(self, model: Model) -> bool:
        """True when a configured key reaches *model* and the active policies permit it."""
        return self.is_available(model) and self.policy_allows(model)

    def _may_use_deepseek_direct(self) -> bool:
        """DeepSeek's own API does not rule out training on what it receives."""
        return bool(self._deepseek_api_key) and not self.forbids_training()

    def openrouter_body(self) -> dict[str, Any]:
        """Extra request fields the active policies need on every OpenRouter call.

        ``deny`` leaves out every endpoint that may train on the data; with none
        left, OpenRouter refuses the request.
        """
        return no_training_request(self.forbids_training())

    @property
    def has_openrouter_key(self) -> bool:
        return bool(self._openrouter_api_key)

    async def decide(
        self, model: DecisionModel, state: dict[str, Any], questions: dict[str, Any]
    ) -> dict[str, Any]:
        """Ask a decision model typed questions about *state*. OpenRouter only."""
        from . import decisions

        if not self._openrouter_api_key:
            raise AuthenticationError("A decision model needs OPENROUTER_API_KEY.")
        if self.enforce_policy is not None:
            self.enforce_policy(model)
        return await decisions.ask(self._openrouter_api_key, model.value, state, questions)

    def _uses_openai_direct(self, model_id: str) -> bool:
        """OpenAI is called directly only when there is no OpenRouter key."""
        return (
            not self._openrouter_api_key
            and bool(self._openai_api_key)
            and _is_openai_chat_model(model_id)
        )

    async def call(
        self,
        model: Model | str,
        prompt: str,
        system: str | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        **kwargs: Any,
    ) -> APIResponse:
        """
        Make an API call to the specified model.

        Args:
            model: The `Model` enum member or model string to use.
            prompt: The user prompt.
            system: The system prompt (optional).
            max_tokens: Maximum tokens for the completion.
            temperature: Sampling temperature.
            **kwargs: Additional parameters for the OpenAI API.

        Returns:
            An `APIResponse` object with the result.
        """
        # Resolve Model enum vs string
        from ..models import Model as _Model

        if model is None:
            model = _Model.GPT_4O_MINI

        if isinstance(model, str):
            model_id = model
            model_enum = self._resolve_model_enum(model)
        else:
            model_enum = model
            model_id = model.value

        requested = model_id
        model_id, model_enum = resolve_retired(model_id, model_enum)
        if model_id != requested:
            logger.info("Model %s is retired; calling %s", requested, model_id)

        if self.enforce_policy is not None:
            # An unknown model string was resolved to a stand-in enum above; check
            # what will really be called.
            self.enforce_policy(model_enum if model_enum.value == model_id else model_id)

        bypass_cache = kwargs.pop("bypass_cache", False)
        if not bypass_cache and self.cache:
            cached = await self.cache.get(model_id, prompt, max_tokens, system or "", temperature)
            if cached:
                logger.debug(f"Cache hit for {model_id}")
                return APIResponse(
                    text=cached["response"],
                    input_tokens=cached.get("tokens_input", 0),
                    output_tokens=cached.get("tokens_output", 0),
                    model=model_enum,
                    cost_usd=cached.get("cost", 0.0),
                    latency_ms=cached.get("latency", 0.0),
                    cached=True,
                )

        # The cache stays keyed by the length the caller asked for.
        send_tokens = with_reasoning_room(model_id, max_tokens)

        start_time = asyncio.get_event_loop().time()
        provider = get_provider(model_enum)
        use_deepseek_direct = provider == "deepseek" and self._may_use_deepseek_direct()
        request_model_id = _to_deepseek_model_id(model_id) if use_deepseek_direct else model_id
        use_openai_direct = self._uses_openai_direct(model_id)
        if use_openai_direct:
            request_model_id = model_id.removeprefix("openai/")
        client = await self._get_client_for_model(model_enum)
        messages = [{"role": "user", "content": prompt}]
        if system:
            messages.insert(0, {"role": "system", "content": system})

        timeout = with_reasoning_time(model_id, kwargs.pop("timeout", _REQUEST_TIMEOUT_SECONDS))
        # Pop other non-standard arguments from older client interface
        # Callers ask for retries by name; the SDK does the retrying.
        kwargs["max_retries"] = kwargs.pop("retries", _MAX_RETRIES)
        task_type = kwargs.pop("task_type", None)
        kwargs.pop("response_schema", None)
        kwargs.pop("fallback_models", None)
        kwargs.pop("policy", None)
        if use_openai_direct:
            kwargs["openai_direct"] = True
        elif not use_deepseek_direct:
            body = with_reasoning_effort(model_id, kwargs.pop("extra_body", None), task_type)
            if required := self.openrouter_body():
                body["provider"] = {**(body.get("provider") or {}), **required["provider"]}
            if body:
                kwargs["extra_body"] = body

        try:
            async with (await self.circuit_breakers.get(model_id)).context():
                try:
                    dispatch_res = await self._dispatch(
                        client=client,
                        model_id=request_model_id,
                        messages=messages,
                        max_tokens=send_tokens,
                        temperature=temperature,
                        timeout=timeout,
                        **kwargs,
                    )
                except Exception:
                    if not use_deepseek_direct or not self._openrouter_api_key:
                        raise
                    logger.warning(
                        "DeepSeek direct API call to %s failed; retrying through OpenRouter",
                        request_model_id,
                        exc_info=True,
                    )
                    openrouter_client = await self._get_openrouter_client()
                    dispatch_res = await self._dispatch(
                        client=openrouter_client,
                        model_id=model_id,
                        messages=messages,
                        max_tokens=send_tokens,
                        temperature=temperature,
                        timeout=timeout,
                        **kwargs,
                    )
                latency = asyncio.get_event_loop().time() - start_time

                if (
                    isinstance(dispatch_res, APIResponse)
                    or hasattr(dispatch_res, "__mock_self__")
                    or (hasattr(dispatch_res, "text") and not hasattr(dispatch_res, "choices"))
                ):
                    # It's already an APIResponse (or a mocked one from tests)
                    api_response = APIResponse(
                        text=getattr(dispatch_res, "text", ""),
                        model=model_enum,
                        input_tokens=getattr(dispatch_res, "input_tokens", 0),
                        output_tokens=getattr(dispatch_res, "output_tokens", 0),
                        cost_usd=getattr(dispatch_res, "cost_usd", 0.0),
                        latency_ms=getattr(dispatch_res, "latency_ms", 0.0),
                        cached=getattr(dispatch_res, "cached", False),
                        raw_response=getattr(dispatch_res, "raw_response", None),
                    )
                else:
                    # It's a real ChatCompletion response
                    response = dispatch_res
                    completion_text = response.choices[0].message.content or ""
                    prompt_tokens = response.usage.prompt_tokens if response.usage else 0
                    completion_tokens = response.usage.completion_tokens if response.usage else 0

                    cost = billed_cost(response.usage)
                    if cost is None:
                        cost_rates = self._cost_service.get_cost(model_enum)
                        cost = (
                            prompt_tokens * cost_rates.get("input", 0.0)
                            + completion_tokens * cost_rates.get("output", 0.0)
                        ) / 1_000_000

                    api_response = APIResponse(
                        text=completion_text,
                        model=model_enum,
                        cost=cost,
                        latency=latency,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        raw_response=response,
                    )

                if not bypass_cache and self.cache:
                    await self.cache.put(
                        model_id,
                        prompt,
                        max_tokens,
                        api_response.text,
                        api_response.input_tokens,
                        api_response.output_tokens,
                        system or "",
                        temperature,
                    )

                # Record telemetry if a collector is wired
                if self._telemetry is not None:
                    try:
                        self._telemetry.record_call(
                            model=model_enum,
                            latency_ms=latency * 1000.0,
                            cost_usd=api_response.cost_usd,
                            success=True,
                        )
                    except Exception:
                        logger.debug("Telemetry record_call failed for %s", model_id, exc_info=True)

                return api_response
        except Exception as e:
            # Record failure telemetry
            if self._telemetry is not None:
                try:
                    self._telemetry.record_call(
                        model=model_enum,
                        latency_ms=0.0,
                        cost_usd=0.0,
                        success=False,
                    )
                except Exception:
                    logger.debug(
                        "Telemetry record_call (failure) failed for %s", model_id, exc_info=True
                    )
            logger.error("API call to %s failed: %s", model_id, e)
            raise

    async def _dispatch(
        self,
        client: "AsyncInstructor[AsyncOpenAI]",
        model_id: str,
        messages: list[dict[str, str]],
        max_tokens: int,
        temperature: float,
        timeout: float,
        **kwargs: Any,
    ) -> Any:
        """Surgically isolated method to perform the raw API request, allowing tests to mock it."""
        # Opt-in OpenRouter server-side JSON repair for structured-output requests.
        _maybe_add_response_healing(kwargs, getattr(self, "_or_opts", None))
        max_retries = kwargs.pop("max_retries", _MAX_RETRIES)
        limits: dict[str, Any] = {"max_tokens": max_tokens, "temperature": temperature}
        if kwargs.pop("openai_direct", False):
            limits = _openai_limits(model_id, max_tokens, temperature)
        if "response_model" not in kwargs:
            return await client.client.with_options(
                max_retries=max_retries
            ).chat.completions.create(
                model=model_id,
                messages=messages,
                **limits,
                timeout=timeout,
                **kwargs,
            )
        else:
            return await client.chat.completions.create(
                model=model_id,
                messages=messages,
                **limits,
                timeout=timeout,
                **kwargs,
            )

    async def _get_client_for_model(self, model: Model) -> "AsyncInstructor[AsyncOpenAI]":
        """Get or create an API client for the requested model."""
        provider = get_provider(model)

        if provider == "deepseek":
            if self._may_use_deepseek_direct():
                logger.info("Using DeepSeek API client for model %s", model.value)
                return await self._get_deepseek_client()
            logger.warning(
                "DeepSeek's own API has no key or is ruled out by a no-training policy. "
                "Falling back to OpenRouter."
            )

        if self._uses_openai_direct(model.value):
            return await self._get_openai_client()

        # Grok (x-ai/*) models go through OpenRouter like the rest. A direct xAI
        # client needs api.x.ai plus xAI-native model ids; add it with that mapping.
        # Default to OpenRouter client
        return await self._get_openrouter_client()

    async def _get_openrouter_client(self) -> "AsyncInstructor[AsyncOpenAI]":
        """Get or create the shared OpenRouter client."""
        if not self._openrouter_api_key:
            raise AuthenticationError(
                "OpenRouter API key not found. Set OPENROUTER_API_KEY environment variable: "
                "the other configured keys cannot reach this model."
            )
        if self._default_client is None:
            self._default_client = await self._create_openrouter_client()
        return self._default_client

    async def _get_deepseek_client(self) -> "AsyncInstructor[AsyncOpenAI]":
        """Get or create the direct DeepSeek API client."""
        client = self._provider_clients.get("deepseek")
        if client is None:
            client = await self._create_deepseek_client()
            self._provider_clients["deepseek"] = client
        return client

    async def _get_openai_client(self) -> "AsyncInstructor[AsyncOpenAI]":
        """Get or create the direct OpenAI API client."""
        client = self._provider_clients.get("openai")
        if client is None:
            import instructor

            logger.info("Creating new OpenAI client")
            client = instructor.from_openai(
                # Explicit, so that an OPENAI_BASE_URL meant for another tool is ignored.
                AsyncOpenAI(base_url=_OPENAI_BASE_URL, api_key=self._openai_api_key),
                mode=self._instructor_mode(),
            )
            self._provider_clients["openai"] = client
        return client

    async def _create_openrouter_client(self) -> "AsyncInstructor[AsyncOpenAI]":
        """Create a new OpenRouter client."""
        logger.info("Creating new OpenRouter client")
        import instructor

        client = instructor.from_openai(
            AsyncOpenAI(
                base_url=_OPENROUTER_BASE_URL,
                api_key=self._openrouter_api_key,
            ),
            mode=self._instructor_mode(),
        )
        return client

    async def _create_deepseek_client(self) -> "AsyncInstructor[AsyncOpenAI]":
        """Create a new direct DeepSeek client."""
        if not self._deepseek_api_key:
            raise AuthenticationError(
                "DeepSeek API key not found. Set DEEPSEEK_API_KEY environment variable."
            )
        logger.info("Creating new DeepSeek client")
        import instructor

        client = instructor.from_openai(
            AsyncOpenAI(
                base_url=_DEEPSEEK_BASE_URL,
                api_key=self._deepseek_api_key,
            ),
            mode=self._instructor_mode(),
        )
        return client


async def validate_model_available(model: Model) -> bool:
    """Check if a model is available on OpenRouter."""
    import aiohttp

    async with aiohttp.ClientSession() as session:
        try:
            async with session.get(OPENROUTER_MODELS_URL) as response:
                if response.status == 200:
                    data = await response.json()
                    available_models = [m["id"] for m in data.get("data", [])]
                    return model.value in available_models
                return False
        except Exception:
            return False


_SORT_ALIASES = {":nitro": "throughput", ":floor": "price"}


def _is_openai_chat_model(model_id: str) -> bool:
    """True for models that OpenAI itself serves through Chat Completions.

    gpt-oss is open weights only, and the codex and pro models answer only
    through the Responses API, which this client does not speak.
    """
    name = model_id.removeprefix("openai/")
    return (
        name != model_id
        and name.startswith(("gpt-", "o1", "o3", "o4"))
        and not name.startswith("gpt-oss")
        and not name.endswith("-pro")
        and not any(part in name for part in ("codex", "image", ":"))
    )


def _openai_limits(model_id: str, max_tokens: int, temperature: float) -> dict[str, Any]:
    """Length and temperature as OpenAI's own API accepts them.

    Reasoning models refuse ``max_tokens`` and any temperature but the default.
    """
    limits: dict[str, Any] = {"max_completion_tokens": max_tokens}
    if model_id.startswith("gpt-4"):
        limits["temperature"] = temperature
    return limits


def _to_deepseek_model_id(model_id: str) -> str:
    """Convert an OpenRouter DeepSeek slug to DeepSeek's native model id."""
    if model_id.startswith("deepseek/"):
        return model_id.removeprefix("deepseek/")
    return model_id


def _resolve_provider_variant(model_id: str) -> tuple[str, str | None, bool]:
    """Resolve OpenRouter sorting-alias suffixes on a model slug.

    Returns ``(model_id, sort_override, exacto_requested)``:
      - ``:nitro``/``:floor`` are stripped from the slug and mapped to a
        ``provider.sort`` value ("throughput"/"price").
      - ``:exacto`` is kept on the slug (OpenRouter resolves it natively) and
        flagged so the caller does not override it with a task-strategy sort.
      - Endpoint variants and plain slugs are returned unchanged.
    """
    for suffix, sort in _SORT_ALIASES.items():
        if model_id.endswith(suffix):
            return model_id[: -len(suffix)], sort, False
    if model_id.endswith(":exacto"):
        return model_id, None, True
    return model_id, None, False


def _maybe_add_response_healing(request_params: dict, opts) -> None:
    """Add the OpenRouter ``response-healing`` plugin to a request when enabled.

    Only applies to non-streaming structured-output requests (those carrying a
    ``response_format``). The plugin repairs malformed JSON server-side
    (brackets, trailing commas, markdown fences); it cannot fix ``max_tokens``
    truncation. Idempotent and safe when ``opts`` is None.

    ``plugins`` is an OpenRouter-specific field, not a parameter of the OpenAI
    SDK's ``chat.completions.create()`` — so it is routed through ``extra_body``
    (which the SDK merges into the JSON request body) rather than set as a
    top-level kwarg, which would raise ``TypeError``.
    """
    if opts is None or not getattr(opts, "USE_RESPONSE_HEALING", False):
        return
    if "response_format" not in request_params or request_params.get("stream"):
        return
    extra_body = request_params.setdefault("extra_body", {})
    plugins = extra_body.setdefault("plugins", [])
    if not any(isinstance(p, dict) and p.get("id") == "response-healing" for p in plugins):
        plugins.append({"id": "response-healing"})
        logger.debug("Response-healing plugin enabled (via extra_body)")


__all__ = [
    "APIResponse",
    "AuthenticationError",
    "UnifiedClient",
    "validate_model_available",
    "_to_deepseek_model_id",
    "_resolve_provider_variant",
    "_maybe_add_response_healing",
]
