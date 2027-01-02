"""Install, start and test a finished project, inside Docker only.

The image holds the project's own libraries. Installing them is the one step with network
access, and none of the project's code is in the image then. The code runs afterwards in
the sandbox: no network, no user files, no keys.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import tempfile
from collections.abc import Mapping
from pathlib import Path

from ...domain.ports import ProjectProbeResult
from .docker_sandbox import DockerSandbox

logger = logging.getLogger("orchestrator.infrastructure.sandboxes.project_probe")

_BUILD_TIMEOUT_S = 900.0
_RUN_TIMEOUT_S = 240.0
_DOCKERFILE = """FROM python:3.12-slim
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt
"""

_PIP_ERROR = re.compile(r"(?:^|\s)(?:ERROR:|error:) (?!failed to)", re.M)
_NO_NETWORK = re.compile(r"Retrying \(|Temporary failure in name resolution|Network is unreachable")

# Starts the server and asks it for its API description. Runs inside the container.
_START = """
import subprocess, sys, time, urllib.error, urllib.request
log = open("/tmp/server.log", "w+")
server = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", sys.argv[1], "--port", "8765"], stdout=log, stderr=log
)
answer = None
for _ in range(60):
    time.sleep(0.5)
    if server.poll() is not None:
        break
    try:
        with urllib.request.urlopen("http://127.0.0.1:8765/openapi.json", timeout=5) as reply:
            answer = reply.status
    except urllib.error.HTTPError as error:
        answer = error.code
    except OSError:
        continue
    break
server.kill()
server.wait()
if answer is None or answer >= 500:
    log.seek(0)
    print(log.read()[-4000:])
    print(f"openapi.json answered {answer}" if answer else "the server did not start")
    sys.exit(1)
"""


class DockerProjectProbe:
    """Tries a project out in Docker; does nothing at all when Docker is not there."""

    async def try_out(
        self,
        files: Mapping[str, str],
        requirements: list[str],
        entry: str,
        test_requirements: list[str],
    ) -> ProjectProbeResult | None:
        """Install, start (*entry* is "module:app") and test *files*; None without Docker."""
        from . import resolve_sandbox  # that module imports this one

        try:
            # Asks the docker command line, which can take seconds.
            await asyncio.to_thread(resolve_sandbox, tier="docker")
        except RuntimeError:
            return None
        image, error = await self._image([*requirements, *test_requirements])
        if error:
            # Only pip itself can say that a library is wrong. Anything else, such as a
            # lost connection, is no fault of the project.
            blame = _PIP_ERROR.search(error) and not _NO_NETWORK.search(error)
            if not blame:
                logger.warning("The project's libraries could not be installed: %s", error)
            return ProjectProbeResult(installed=False if blame else None, error=_errors(error))

        result = ProjectProbeResult(installed=True)
        sandbox = DockerSandbox(image)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            for path, text in files.items():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(text, encoding="utf-8")
            (root / "_start_check.py").write_text(_START, encoding="utf-8")
            # The workspace is read-only, and a project may create its database in it.
            copy = "cp -r /workspace /tmp/project && cd /tmp/project && export HOME=/tmp && "
            if entry:
                code, out, err = await sandbox.exec(
                    ["sh", "-c", copy + 'python _start_check.py "$0"', entry],
                    cwd=root,
                    timeout_s=_RUN_TIMEOUT_S,
                )
                result.started = code == 0
                if code != 0:
                    result.error = (out + err).strip()[-3000:]
                    return result
            if any(Path(p).name.startswith("test_") and p.endswith(".py") for p in files):
                code, out, err = await sandbox.exec(
                    ["sh", "-c", copy + "python -m pytest -q --tb=short -p no:cacheprovider"],
                    cwd=root,
                    timeout_s=_RUN_TIMEOUT_S,
                )
                text = (out + err).strip()
                result.tests_ok = code == 0
                result.tests_summary = text.splitlines()[-1] if text else f"exit code {code}"
                result.tests_passed = _count(r"(\d+) passed", text)
                result.tests_failed = _count(r"(\d+) failed", text) + _count(r"(\d+) error", text)
                if code != 0:
                    result.error = text[-3000:]
        return result

    async def _image(self, requirements: list[str]) -> tuple[str, str]:
        """Return (image with *requirements* installed, error). It is kept for later runs."""
        text = "\n".join(requirements) + "\n"
        name = "orch-project-" + hashlib.sha256((_DOCKERFILE + text).encode()).hexdigest()[:16]
        code, _ = await _docker("image", "inspect", name, timeout_s=30.0)
        if code == 0:
            return name, ""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            (Path(folder) / "Dockerfile").write_text(_DOCKERFILE, encoding="utf-8")
            (Path(folder) / "requirements.txt").write_text(text, encoding="utf-8")
            logger.info("Installing the project's %d libraries in Docker", len(requirements))
            code, log = await _docker("build", "-t", name, folder, timeout_s=_BUILD_TIMEOUT_S)
        if code == 0:
            return name, ""
        return "", log or "docker build failed"


def _errors(log: str) -> str:
    """Return the lines of a build log that say what went wrong."""
    errors = [line for line in log.splitlines() if "ERROR" in line or "error:" in line]
    return "\n".join(errors[-8:]) or log[-1500:]


def _count(pattern: str, text: str) -> int:
    found = re.findall(pattern, text)
    return int(found[-1]) if found else 0


async def _docker(*args: str, timeout_s: float) -> tuple[int, str]:
    """Run a docker command; return (exit code, all output)."""
    process = await asyncio.create_subprocess_exec(
        "docker",
        *args,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(process.communicate(), timeout_s)
    except BaseException as exc:
        process.kill()
        await process.wait()
        if isinstance(exc, asyncio.TimeoutError):
            return -1, f"ERROR: docker {args[0]} took longer than {timeout_s:.0f} seconds"
        raise
    return process.returncode or 0, out.decode("utf-8", errors="replace")
