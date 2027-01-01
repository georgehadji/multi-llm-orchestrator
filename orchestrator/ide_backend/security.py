"""Bind and CORS policy for the IDE service (SEC-001).

The IDE exposes session creation, file access and orchestrator control. Before
this module it bound to ``0.0.0.0`` by default and mounted CORS with
``allow_origins=["*"]`` and ``allow_credentials=True``, so anything that could
reach the port — or any origin a browser visited — had an unauthenticated
control plane.

The rules here are deliberately small and fail closed:

* loopback is the default and needs no ceremony;
* any other bind target requires an explicit ``ORCHESTRATOR_IDE_ALLOW_REMOTE``
  opt-in *and* authentication;
* origins are an explicit list, never ``*`` while credentials are enabled.
"""

from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit

__all__ = [
    "DEFAULT_PORT",
    "InsecureBindError",
    "allowed_hosts",
    "allowed_origins",
    "is_loopback",
    "remote_allowed",
    "validate_bind_target",
]

DEFAULT_PORT = 8765


def _default_origins(port: int) -> list[str]:
    """Origins the local dev setup actually uses (Vite dev server + the IDE port)."""
    # 3000 is the port in ide_frontend/vite.config.js, 5173 is Vite's own default.
    ports = [":3000", ":5173", "" if port == 80 else f":{port}"]  # browsers leave out :80
    return [f"http://{host}{p}" for host in ("localhost", "127.0.0.1") for p in ports]


_TRUTHY = frozenset({"1", "true", "yes", "on"})

ALLOW_REMOTE_ENV = "ORCHESTRATOR_IDE_ALLOW_REMOTE"
ALLOWED_ORIGINS_ENV = "ORCHESTRATOR_IDE_ALLOWED_ORIGINS"


class InsecureBindError(RuntimeError):
    """The requested configuration would expose the IDE unsafely.

    Raised at startup rather than logged as a warning: a warning on a service
    that is already listening does not un-expose it.
    """


def is_loopback(host: str) -> bool:
    """True if `host` can only be reached from this machine.

    ``localhost`` is accepted by name; everything else must parse as a loopback
    IP. A hostname that is not ``localhost`` is treated as non-loopback because
    resolving it here would be a DNS call whose answer can change.
    """
    if not host:
        return False
    candidate = host.strip().lower()
    if candidate == "localhost":
        return True
    try:
        return ipaddress.ip_address(candidate).is_loopback
    except ValueError:
        return False


def remote_allowed() -> bool:
    """True if the operator explicitly opted in to non-loopback binding."""
    return os.getenv(ALLOW_REMOTE_ENV, "").strip().lower() in _TRUTHY


def allowed_origins(port: int = DEFAULT_PORT) -> list[str]:
    """The CORS origin allowlist for a server on `port`.

    Defaults to the loopback dev origins. Any ``*`` is refused outright
    because the app sends credentials, and wildcard-plus-credentials is the
    combination that makes every visited site a same-origin client. Inside an
    origin it matches nothing here, but `allowed_hosts` would read it as a pattern.
    """
    raw = os.getenv(ALLOWED_ORIGINS_ENV, "").strip()
    if not raw:
        return _default_origins(port)

    origins = [origin.strip() for origin in raw.split(",") if origin.strip()]
    if "*" in raw:
        raise InsecureBindError(
            f"wildcard '*' in {ALLOWED_ORIGINS_ENV} cannot be combined with "
            "credentialed CORS; list the exact origins instead"
        )
    return origins or _default_origins(port)


def allowed_hosts(host: str, origins: list[str]) -> list[str] | None:
    """Host names a server bound to `host` answers to, or None for any.

    A page whose DNS name was re-pointed at 127.0.0.1 is same-origin to the
    browser, so CORS never sees it. Its Host header still names the page (DNS
    rebinding). The names in `origins` are ones the operator trusts already.

    shortcut: no check on ::1, whose bracketed Host older Starlette versions cannot
    parse. A server that is reachable from outside must authenticate instead.
    """
    if not is_loopback(host) or ":" in host:
        return None
    names = {urlsplit(origin).hostname for origin in origins}
    return sorted(
        {"localhost", "127.0.0.1", "[::1]", host.strip().lower()} | {n for n in names if n}
    )


def validate_bind_target(host: str, *, allow_remote: bool, auth_required: bool) -> None:
    """Raise `InsecureBindError` if binding `host` would expose the IDE unsafely.

    Args:
        host: the interface the server is about to bind.
        allow_remote: operator opt-in, normally `remote_allowed()`.
        auth_required: whether the service authenticates requests.
    """
    if is_loopback(host):
        return

    if not allow_remote:
        raise InsecureBindError(
            f"refusing to bind the IDE server to non-loopback host {host!r}. "
            f"Set {ALLOW_REMOTE_ENV}=true to opt in explicitly."
        )

    if not auth_required:
        raise InsecureBindError(
            f"refusing to bind the IDE server to {host!r} without authentication. "
            "A remotely reachable IDE must authenticate every request (SEC-001)."
        )
