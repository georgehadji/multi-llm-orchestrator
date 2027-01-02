"""Which servers a generated Python project needs, and how it is told their address."""

from __future__ import annotations

import re
from collections.abc import Mapping

from ..domain.project_services import SERVICES, Service
from ..domain.pypi_names import imported_names
from .project_layout import is_test
from .project_settings import Setting, settings_of

_LOCAL = re.compile(r"\b(?:localhost|127\.0\.0\.1)\b")


def needed_services(files: Mapping[str, str]) -> list[Service]:
    """Return the servers that the project itself uses. What only its tests import is no need."""
    code = {p: t for p, t in files.items() if p.endswith(".py") and not is_test(p)}
    names = set().union(*(imported_names(text) for text in code.values()))
    defaults = [setting.default for setting in settings_of(code)]
    return [
        service
        for service in SERVICES
        if names & service.imports
        or (service.schemes and any(d.startswith(service.schemes) for d in defaults))
    ]


def service_settings(files: Mapping[str, str]) -> dict[str, dict[str, str]]:
    """Return service name -> the settings that point the project to it on its own computer."""
    settings = settings_of(files)
    return {
        service.name: {
            setting.name: value
            for setting in settings
            if service.port and (value := _address(service, setting))
        }
        for service in needed_services(files)
    }


def _address(service: Service, setting: Setting) -> str:
    """Return what *setting* must be, or "" when it is right already or about something else."""
    name, default = setting.name.upper(), setting.default
    if default.startswith(service.schemes):
        path = re.sub(r"^\w+://[^/]*", "", default)
        return "" if _LOCAL.search(default) else f"{service.name}://localhost:{service.port}{path}"
    if service.name.upper() not in name or _LOCAL.search(default):
        return ""
    if re.search(r"(?:^|_)(?:URL|URI|DSN)$", name):
        return f"{service.name}://localhost:{service.port}/0"
    if re.search(r"(?:^|_)HOST(?:NAME)?$", name):
        return "localhost"
    if name.endswith("PORT"):
        return str(service.port)
    return ""
