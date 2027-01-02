"""DockerSandbox — --network=none --read-only --cap-drop=ALL isolation.

Implements the ``SandboxPort`` contract at the Docker tier (F-3). Used for
untrusted model-authored code that requires network denial and kernel-level
containment. Selected automatically when the Docker daemon is reachable
unless ``ORCH_SANDBOX_TIER=subprocess`` is set.

Container flags (per implementation plan §F-3):

* ``--network=none``            — no outbound connections
* ``--read-only``               — no writes to the container filesystem
* ``--cap-drop=ALL``            — no kernel capabilities
* ``--pids-limit=256``          — fork bomb cap
* ``--memory=512m``             — memory bomb cap
* ``--tmpfs /tmp``              — writable scratch, tmpfs-backed (memory only)
* workspace bind-mounted ``:ro`` and used as the working directory
* ``--name``                    — lets a timeout or cancellation remove it
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

from ...domain.testing_models import IsolationLevel
from .subprocess_sandbox import _DETERMINISM_PINS

logger = logging.getLogger(__name__)

# Docker image used to execute model-authored code. Configurable so
# deployments can pre-pull a pinned-by-digest image (Phase 7 / P-4 pins
# *emitted* images; the sandbox image is an operational knob).
# The default has no pytest: docker/sandbox.Dockerfile builds one that does.
DEFAULT_SANDBOX_IMAGE = "python:3.12-slim"

# Container resource caps (mirror the plan's F-3 table).
_MEMORY_LIMIT = "512m"
_PIDS_LIMIT = "256"
_REMOVE_TIMEOUT_S = 10.0
_REMOVE_RETRY_S = 0.2


def _docker_available() -> bool:
    """Return True if the Docker CLI responds (cached per process)."""
    if _docker_available._checked:  # type: ignore[attr-defined]
        return _docker_available._result  # type: ignore[attr-defined]
    try:
        result = subprocess.run(  # nosec B603 - fixed arg list, no shell
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        ok = result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    _docker_available._checked = True  # type: ignore[attr-defined]
    _docker_available._result = ok  # type: ignore[attr-defined]
    return ok


_docker_available._checked = False  # type: ignore[attr-defined]
_docker_available._result = False  # type: ignore[attr-defined]


class DockerSandbox:
    """Docker-tier isolation: network denied, read-only FS, resource caps."""

    level = IsolationLevel.DOCKER

    def __init__(
        self,
        image: str | None = None,
        *,
        memory: str = _MEMORY_LIMIT,
        scratch: Mapping[str, str] | None = None,
        copied: str = "",
        pids: str = _PIDS_LIMIT,
    ) -> None:
        """Initialize the sandbox.

        Args:
            image: Docker image to run. Defaults to
                ``ORCH_SANDBOX_IMAGE`` or ``python:3.12-slim``.
            memory: Most memory the container may use.
            scratch: More writable folders in the container, with the size of each.
            copied: A folder of the image that the run gets its own writable copy of.
            pids: Most processes and threads that may run at once.
        """
        self.image = image or os.environ.get("ORCH_SANDBOX_IMAGE", DEFAULT_SANDBOX_IMAGE)
        self._memory = memory
        self._scratch = dict(scratch or {})
        self._copied = copied
        self._pids = pids

    async def exec(
        self,
        argv: list[str],
        *,
        cwd: Path,
        env: dict[str, str] | None = None,
        timeout_s: float = 60.0,
    ) -> tuple[int, str, str]:
        """Run *argv* inside the container with the workspace mounted read-only.

        Args:
            argv: Command and arguments (runs inside the container).
            cwd: Host directory mounted at ``/workspace`` (read-only).
            env: Optional environment variables forwarded as ``-e`` pairs.
                Sensitive host env is never forwarded — callers must pass an
                explicit, scrubbed dict.
            timeout_s: Maximum wall-clock time.

        Returns:
            Tuple of (exit_code, stdout_str, stderr_str).
        """
        name = f"orch-sandbox-{uuid.uuid4().hex}"
        cmd = [
            "docker",
            "run",
            "--rm",
            "--name",
            name,
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            f"--pids-limit={self._pids}",
            f"--memory={self._memory}",
            "--tmpfs",
            "/tmp:rw,size=64m",  # nosec B108 - container-internal tmpfs mount, not a host path
            "--workdir",
            "/workspace",
            "-v",
            f"{cwd}:/workspace:ro",
        ]
        for path, size in self._scratch.items():
            cmd.extend(["--tmpfs", f"{path}:rw,exec,size={size}"])
        if self._copied:
            # A volume without a name starts as a copy, and --rm removes it.
            cmd.extend(["--mount", f"type=volume,dst={self._copied}"])
        if hasattr(os, "getuid"):
            # Without its capabilities, root in the container cannot read a private
            # folder of the user who started this, and temporary folders are private.
            cmd.extend(["--user", f"{os.getuid()}:{os.getgid()}"])
        for report in cwd.glob(".orch-*-report.json"):  # see TestRunnerBase.run
            cmd.extend(["-v", f"{report}:/workspace/{report.name}:rw"])
        for key, value in {**(env or {}), **_DETERMINISM_PINS}.items():
            cmd.extend(["-e", f"{key}={value}"])
        cmd.append(self.image)
        cmd.extend(argv)

        proc = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                stdin=asyncio.subprocess.DEVNULL,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(), timeout=timeout_s
            )
        except asyncio.TimeoutError:
            await _stop(proc, name, bool(self._copied))
            return -1, "", f"Timeout after {timeout_s}s"
        except asyncio.CancelledError:
            await _stop(proc, name, bool(self._copied))
            raise
        except FileNotFoundError:
            return 127, "", "docker executable not found"
        except OSError as exc:
            return 126, "", f"Failed to launch docker: {exc}"

        stdout = stdout_bytes.decode("utf-8", errors="replace") if stdout_bytes else ""
        stderr = stderr_bytes.decode("utf-8", errors="replace") if stderr_bytes else ""
        return proc.returncode or 0, stdout, stderr


async def _stop(
    client: asyncio.subprocess.Process | None, name: str, volumes: bool = False
) -> None:
    """Stop a run. Killing the docker client alone leaves its container running."""
    if client is not None:
        try:
            client.kill()
        except ProcessLookupError:
            pass
    # In a thread: another cancellation or the end of the event loop would stop a task.
    loop = asyncio.get_running_loop()
    arguments = (name, True) if volumes else (name,)
    await asyncio.shield(loop.run_in_executor(None, _remove_container, *arguments))
    if client is not None:
        await client.wait()


def _remove_container(name: str, volumes: bool = False) -> None:
    """Remove a container, which the daemon may still be creating.

    ``docker rm --force`` succeeds for a name that does not exist, so only the name
    in its output shows a removal. A container that appears after the last try stays.
    """
    deadline = time.monotonic() + _REMOVE_TIMEOUT_S
    error = ""
    while time.monotonic() < deadline:
        try:
            rm = subprocess.run(
                ["docker", "rm", "--force", *(["--volumes"] if volumes else []), name],
                capture_output=True,
                text=True,
                timeout=_REMOVE_TIMEOUT_S,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            error = repr(exc)
        else:
            if name in rm.stdout:
                return
            error = "" if "No such container" in rm.stderr else rm.stderr.strip()
        time.sleep(_REMOVE_RETRY_S)
    if error:
        logger.error("Could not remove sandbox container %s: %s", name, error)
