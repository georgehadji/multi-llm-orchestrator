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

from ...domain.ports import AppTrial, CommandOutcome, ProjectProbeResult
from ...domain.project_commands import COMPARE_MIGRATIONS, MIGRATE, MIGRATION_SETTINGS
from .docker_sandbox import DockerSandbox, _docker_available

logger = logging.getLogger("orchestrator.infrastructure.sandboxes.project_probe")

_BUILD_TIMEOUT_S = 900.0
_RUN_TIMEOUT_S = 240.0
_DOCKERFILE = """FROM python:3.12-slim
COPY requirements.txt /requirements.txt
RUN pip install --no-cache-dir -r /requirements.txt
"""

# The libraries go in a folder above the app's, where Node looks next. Their install
# scripts do not run: the manifest is the app's own file, and this step has network access.
_NODE_DOCKERFILE = """FROM node:22-slim
WORKDIR /app
COPY package.json /app/package.json
RUN npm install --legacy-peer-deps --ignore-scripts --no-audit --no-fund
"""
# runtime: (Dockerfile, name of its manifest, where the app runs, memory, writable folders)
_RUNTIMES: dict[str, tuple[str, str, str, str, dict[str, str]]] = {
    "python": (_DOCKERFILE, "requirements.txt", "/tmp/project", "512m", {}),  # nosec B108
    "node": (
        _NODE_DOCKERFILE,
        "package.json",
        "/app/project",
        "3g",
        {"/app/project": "1g"},
    ),
}

# Only the installer itself can say that a library is wrong. Anything else, such as a
# lost connection, is no fault of the project.
_INSTALLER_ERROR = re.compile(
    r"(?:^|\s)(?:ERROR:|error:) (?!failed to)"
    r"|npm error code E(?!CONN|TIMEDOUT|AI_AGAIN|NOTFOUND|NETUNREACH|SOCKET)",
    re.M,
)
_NO_NETWORK = re.compile(
    r"Retrying \(|Temporary failure in name resolution|Network is unreachable"
    r"|EAI_AGAIN|ENOTFOUND|ENETUNREACH"
)

# The server then starts with the database that the migrations made. A table or column that
# only the models have is a fault; other differences are often a matter of taste.
_MIGRATION_FAILED = (97, 98)
_MIGRATE = f"""{MIGRATE} > /tmp/migrate.log 2>&1 || {{ cat /tmp/migrate.log; exit 97; }}
case "$({COMPARE_MIGRATIONS} 2>&1)" in
*"('add_table'"*|*"('add_column'"*)
    echo "The models have tables or columns that no migration creates:"
    {COMPARE_MIGRATIONS} 2>&1 | tail -n 5
    exit 98;;
esac
"""
_NO_DATABASE = re.compile(
    r"[Cc]onnection refused|could not (?:connect|translate host)|Can't connect|Connect call failed"
    r"|Name or service not known|Temporary failure in name resolution"
)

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
        # Asks the docker command line, which can take seconds.
        if not await asyncio.to_thread(_docker_available):
            return None
        manifest = "\n".join([*requirements, *test_requirements]) + "\n"
        image, error = await self._image("python", manifest)
        if error:
            return ProjectProbeResult(installed=_blame(error), error=_errors(error))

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
                start = 'python _start_check.py "$0"'
                migrate = _MIGRATE if MIGRATION_SETTINGS in files else ""
                code, out, err = await sandbox.exec(
                    ["sh", "-c", copy + migrate + start, entry], cwd=root, timeout_s=_RUN_TIMEOUT_S
                )
                if migrate:
                    result.migrated = code not in _MIGRATION_FAILED
                    if not result.migrated and _NO_DATABASE.search(out + err):
                        # It wants a database server, which the sandbox does not have.
                        result.migrated = None
                        code, out, err = await sandbox.exec(
                            ["sh", "-c", copy + start, entry], cwd=root, timeout_s=_RUN_TIMEOUT_S
                        )
                if code != 0:
                    result.error = (out + err).strip()[-3000:]
                if result.migrated is False:
                    return result
                result.started = code == 0
                if code != 0:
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

    async def run_commands(
        self, folder: Path, runtime: str, manifest: str, commands: list[str]
    ) -> AppTrial | None:
        """Install *manifest* and run *commands* in a copy of *folder*; None without Docker.

        *runtime* is "python" or "node". Each command gets a new copy.
        """
        # Asks the docker command line, which can take seconds.
        if not await asyncio.to_thread(_docker_available):
            return None
        image, error = await self._image(runtime, manifest)
        if error:
            return AppTrial(installed=_blame(error), error=_errors(error))

        trial = AppTrial(installed=True)
        _, _, workdir, memory, scratch = _RUNTIMES[runtime]
        sandbox = DockerSandbox(image, memory=memory, scratch=scratch)
        # A program may wait for its user, so its input stays open and empty.
        prepare = (
            f"mkdir -p {workdir} && find . -mindepth 1 -maxdepth 1 ! -name node_modules "
            f"! -name .git ! -name .venv -exec cp -r -t {workdir} {{}} + && "
            f"mkdir -p {workdir}/node_modules && cd {workdir} && mkfifo /tmp/stdin && "
            "export HOME=/tmp CI=1 NEXT_TELEMETRY_DISABLED=1 && "
            "{ sleep 3600 > /tmp/stdin & } && "
        )
        for command in commands:
            code, out, err = await sandbox.exec(
                ["sh", "-c", f"{prepare} {{ {command}\n}} < /tmp/stdin"],
                cwd=folder.resolve(),
                timeout_s=_RUN_TIMEOUT_S,
            )
            text = f"{err}\n{out}".strip()
            blocked = code != 0 and bool(_NO_NETWORK.search(text))
            trial.outcomes.append(CommandOutcome(code, text[-3000:], needs_network=blocked))
        return trial

    async def _image(self, runtime: str, manifest: str) -> tuple[str, str]:
        """Return (image with *manifest* installed, error). It is kept for later runs."""
        dockerfile, manifest_name = _RUNTIMES[runtime][:2]
        name = "orch-project-" + hashlib.sha256((dockerfile + manifest).encode()).hexdigest()[:16]
        code, _ = await _docker("image", "inspect", name, timeout_s=30.0)
        if code == 0:
            return name, ""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            (Path(folder) / "Dockerfile").write_text(dockerfile, encoding="utf-8")
            (Path(folder) / manifest_name).write_text(manifest, encoding="utf-8")
            logger.info("Installing the project's libraries in Docker")
            code, log = await _docker("build", "-t", name, folder, timeout_s=_BUILD_TIMEOUT_S)
        if code == 0:
            return name, ""
        return "", log or "docker build failed"


def _blame(log: str) -> bool | None:
    """Return False (not installable) for the project's own fault, None for any other."""
    if _INSTALLER_ERROR.search(log) and not _NO_NETWORK.search(log):
        return False
    logger.warning("The project's libraries could not be installed: %s", log)
    return None


def _errors(log: str) -> str:
    """Return the lines of a build log that say what went wrong."""
    errors = [line for line in log.splitlines() if re.search("ERROR|error:|npm error", line)]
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
