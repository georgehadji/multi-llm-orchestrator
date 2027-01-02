"""Install, start and test a finished project, inside Docker only.

The image holds the project's own libraries. Installing them is the one step with network
access, and none of the project's code is in the image then. The code runs afterwards in
the sandbox: no network, no user files, no keys.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import shlex
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ...domain.ports import AppTrial, CommandOutcome, ProjectProbeResult
from ...domain.project_commands import (
    COMPARE_MIGRATIONS,
    MIGRATE,
    MIGRATION_SETTINGS,
    TEST_SITE,
)
from .docker_sandbox import DockerSandbox, _docker_available
from .site_check import (
    BROWSER_DOCKERFILE,
    PAGES_LIST,
    PAGES_LIST_NAME,
    SITE_CHECK,
    SITE_CHECK_NAME,
)
from .with_services import (
    LABELS,
    PROVIDED,
    SERVICE_LINE,
    WITH_SERVICES,
    WITH_SERVICES_NAME,
)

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
# A Next.js project is tried out the way its README says: a plain install, which refuses
# versions that do not fit together, in the project's own folder.
_NEXT_DOCKERFILE = """FROM node:22-slim
WORKDIR /app
COPY package.json /app/package.json
RUN npm install --ignore-scripts --no-audit --no-fund && chmod a+rwx /app /app/node_modules \\
    && chmod a+rw /app/*.json
"""


@dataclass(frozen=True)
class _Runtime:
    dockerfile: str
    manifest: str
    workdir: str
    limits: dict[str, Any] = field(default_factory=dict)
    """Arguments of DockerSandbox."""
    timeout_s: float = _RUN_TIMEOUT_S


_RUNTIMES = {
    "python": _Runtime(_DOCKERFILE, "requirements.txt", "/tmp/project"),  # nosec B108
    "node": _Runtime(
        _NODE_DOCKERFILE,
        "package.json",
        "/app/project",
        {"memory": "3g", "scratch": {"/app/project": "1g"}},
    ),
    "next": _Runtime(
        _NEXT_DOCKERFILE,
        "package.json",
        "/app",
        {"memory": "4g", "copied": "/app", "pids": "2048"},
        timeout_s=600.0,
    ),
    "site": _Runtime(
        BROWSER_DOCKERFILE,
        "package.json",
        "/tmp/site",  # nosec B108
        {"memory": "2g", "pids": "1024", "scratch": {"/dev/shm": "512m"}},  # nosec B108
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

# The server still waited for something when its time was up, and said nothing.
_ONLY_SILENCE = re.compile(r"(?:INFO:.*\n|\s)*the server did not start\s*")
_SERVICE_STATE = re.compile(rf"^{SERVICE_LINE} (\w+) (\w+)\n?", re.M)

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

# Starts the built website and asks for each page. Runs inside the container.
_PAGE_FAILED = 97
_WEB_CHECK_NAME = "_web_check.mjs"
_NEXT_TYPES = '/// <reference types="next" />\n/// <reference types="next/image-types/global" />\n'
_WEB_CHECK = """
import { spawn } from 'node:child_process';
let log = '';
const server = spawn('npm', ['start', '--silent', '--', '-p', '8765'], { detached: true });
server.stdout.on('data', (data) => { log += data; });
server.stderr.on('data', (data) => { log += data; });
const failed = [];
for (const page of process.argv.slice(2)) {
  let status = 0;
  for (let n = 0; n < 60 && !status; n++) {
    try {
      const answer = await fetch('http://127.0.0.1:8765' + page, { signal: AbortSignal.timeout(20000) });
      await answer.text();
      status = answer.status;
    } catch {
      await new Promise((done) => setTimeout(done, 500));
    }
  }
  if (!status) { failed.push(`${page} did not answer`); break; }
  if (status >= 400) failed.push(`${page} answered ${status}`);
}
try { process.kill(-server.pid, 'SIGKILL'); } catch {}
if (failed.length) console.log(log.slice(-2000) + '\\n' + failed.join('\\n'));
process.exit(failed.length ? 97 : 0);
"""


class _Runner:
    """Runs commands in fresh copies of one project, next to the servers that it needs."""

    def __init__(
        self,
        sandbox: DockerSandbox,
        root: Path,
        services: Mapping[str, Mapping[str, str]],
        provided: list[str],
        result: ProjectProbeResult,
    ) -> None:
        self._sandbox, self._root, self._result = sandbox, root, result
        self._before = ["python", f"/workspace/{WITH_SERVICES_NAME}"] if provided else []
        self._env = {name: value for key in provided for name, value in services[key].items()}

    async def __call__(self, command: str, *args: str) -> tuple[int, str]:
        """Return (exit code, all output), and note which servers the project reached."""
        # The workspace is read-only, and a project may create its database in it.
        copy = "cp -r /workspace /tmp/project && cd /tmp/project && export HOME=/tmp && "
        code, out, err = await self._sandbox.exec(
            [*self._before, "sh", "-c", copy + command, *args],
            cwd=self._root,
            env=self._env,
            timeout_s=_RUN_TIMEOUT_S,
        )
        for name, state in _SERVICE_STATE.findall(out):
            if self._result.services.get(name) != "used":
                self._result.services[name] = state
        return code, (_SERVICE_STATE.sub("", out) + err).strip()

    def lacks_service(self, text: str) -> bool:
        """True when this failure comes from a server that is not there."""
        return "missing" in self._result.services.values() and bool(
            _NO_DATABASE.search(text) or _ONLY_SILENCE.fullmatch(text)
        )


class DockerProjectProbe:
    """Tries a project out in Docker; does nothing at all when Docker is not there."""

    async def try_out(
        self,
        files: Mapping[str, str],
        requirements: list[str],
        entry: str,
        test_requirements: list[str],
        services: Mapping[str, Mapping[str, str]] | None = None,
    ) -> ProjectProbeResult | None:
        """Install, start (*entry* is "module:app") and test *files*; None without Docker.

        *services* names the servers that the project needs, each with the settings that
        hold its address. One that cannot be there is no fault of the project.
        """
        # Asks the docker command line, which can take seconds.
        if not await asyncio.to_thread(_docker_available):
            return None
        services = services or {}
        manifest = "\n".join([*requirements, *test_requirements]) + "\n"
        provided = [name for name in services if name in PROVIDED]
        image, error = await self._image("python", manifest, "".join(map(PROVIDED.get, provided)))
        if error:
            return ProjectProbeResult(installed=_blame(error), error=_errors(error))

        result = ProjectProbeResult(installed=True)
        result.services = {name: "missing" for name in services if name not in PROVIDED}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            _write(root, {**files, "_start_check.py": _START, WITH_SERVICES_NAME: WITH_SERVICES})
            run = _Runner(DockerSandbox(image), root, services, provided, result)
            if entry:
                start = 'python _start_check.py "$0"'
                migrate = _MIGRATE if MIGRATION_SETTINGS in files else ""
                code, text = await run(migrate + start, entry)
                if migrate:
                    result.migrated = code not in _MIGRATION_FAILED
                    if not result.migrated and _NO_DATABASE.search(text):
                        # It wants a database server, which the sandbox does not have.
                        result.migrated = None
                        code, text = await run(start, entry)
                if result.migrated is not False and code != 0 and run.lacks_service(text):
                    result.started = None
                else:
                    if code != 0:
                        result.error = text[-3000:]
                    if result.migrated is False:
                        return result
                    result.started = code == 0
                    if code != 0:
                        return result
            if any(Path(p).name.startswith("test_") and p.endswith(".py") for p in files):
                code, text = await run("python -m pytest -q --tb=short -p no:cacheprovider")
                result.tests_passed = _count(r"(\d+) passed", text)
                result.tests_failed = _count(r"(\d+) failed", text) + _count(r"(\d+) error", text)
                result.tests_summary = _pytest_summary(text) or f"exit code {code}"
                if code != 0 and run.lacks_service(text):
                    lost = ", ".join(
                        LABELS[n] for n, s in result.services.items() if s == "missing"
                    )
                    result.tests_summary = (
                        f"not tested, because they need {lost} ({result.tests_summary})"
                    )
                    return result
                result.tests_ok = code == 0
                if code != 0:
                    result.error = text[-3000:]
        return result

    async def try_out_site(
        self, files: Mapping[str, str], pages: list[str], others: list[str], has_tests: bool
    ) -> ProjectProbeResult | None:
        """Open *pages* of a plain website in a browser and run its tests; None without Docker.

        *others* are requested without a browser.
        """
        asked = shlex.join([*pages, "--", *others])
        commands = [f"NODE_PATH=/browser/node_modules node {SITE_CHECK_NAME} {asked}"]
        if has_tests:
            commands.append(f"{TEST_SITE} --test-reporter=tap")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            _write(Path(folder), {**files, SITE_CHECK_NAME: SITE_CHECK})
            # The same image for every website: it holds the browser and nothing of the site.
            trial = await self.run_commands(Path(folder), "site", "{}", commands)
        if trial is None:
            return None
        if not trial.installed:
            return ProjectProbeResult(installed=None, error=trial.error)
        opened = trial.outcomes[0]
        result = ProjectProbeResult(installed=True, started=opened.code == 0)
        result.error = "" if result.started else opened.output
        if has_tests:
            tests = trial.outcomes[1]
            result.tests_ok = tests.code == 0
            result.tests_passed = _count(r"^# pass (\d+)", tests.output)
            result.tests_failed = _count(r"^# fail (\d+)", tests.output)
            result.tests_summary = f"{result.tests_passed} passed, {result.tests_failed} failed"
            result.tests_error = "" if result.tests_ok else tests.output
        return result

    async def run_page_script(
        self, files: Mapping[str, str], script: str
    ) -> tuple[dict[str, str] | None, str]:
        """Run *script* of a plain website. Return the .html files that it wrote.

        None for the files says that it failed, or that it could not be run: no error then.
        """
        if not await asyncio.to_thread(_docker_available):
            return None, ""
        image, error = await self._image("site", "{}")
        if error:
            logger.warning("The pages could not be made: %s", error)
            return None, ""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            _write(Path(folder), {**files, PAGES_LIST_NAME: PAGES_LIST})
            run = (
                "cp -r /workspace /tmp/site && cd /tmp/site && export HOME=/tmp && "
                f"node {shlex.quote(script)} 1>&2 && node {PAGES_LIST_NAME}"
            )
            code, out, err = await DockerSandbox(image).exec(
                ["sh", "-c", run], cwd=Path(folder).resolve(), timeout_s=_RUN_TIMEOUT_S
            )
        if code != 0:
            return None, (err or out).strip()[-3000:] or f"exit code {code}"
        return dict(json.loads(out)), ""

    async def try_out_web(
        self, files: Mapping[str, str], pages: list[str], has_tests: bool
    ) -> ProjectProbeResult | None:
        """Install, build, start and test a Next.js project; None without Docker.

        *pages* are the addresses that must answer.
        """
        commands = [
            "npm run --silent typecheck",
            f"npm run --silent build && node {_WEB_CHECK_NAME} {shlex.join(pages)}",
        ]
        if has_tests:
            commands.append("npm test --silent -- --ci 2>&1")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            root = Path(folder)
            _write(root, {**files, _WEB_CHECK_NAME: _WEB_CHECK, "next-env.d.ts": _NEXT_TYPES})
            trial = await self.run_commands(root, "next", files["package.json"], commands)
        if trial is None:
            return None
        result = ProjectProbeResult(installed=trial.installed, error=trial.error)
        if not trial.installed:
            return result
        types, site = trial.outcomes[:2]
        if types.code != 0:
            result.built, result.error = False, types.output
            return result
        if site.code not in (0, _PAGE_FAILED):
            result.built = None if site.needs_network else False
            result.error = site.output
            return result
        result.built, result.started = True, site.code == 0
        if not result.started:
            result.error = site.output
            return result
        if has_tests:
            tests = trial.outcomes[2]
            result.tests_ok = tests.code == 0
            summary = re.search(r"^Tests:\s+(.+)$", tests.output, re.M)
            result.tests_summary = summary[1] if summary else f"exit code {tests.code}"
            result.tests_passed = _count(r"(\d+) passed", result.tests_summary)
            result.tests_failed = _count(r"(\d+) failed", result.tests_summary)
            if tests.code != 0:
                result.error = tests.output
        return result

    async def run_commands(
        self, folder: Path, runtime: str, manifest: str, commands: list[str]
    ) -> AppTrial | None:
        """Install *manifest* and run *commands* in a copy of *folder*; None without Docker.

        *runtime* is "python", "node" or "next". Each command gets a new copy.
        """
        # Asks the docker command line, which can take seconds.
        if not await asyncio.to_thread(_docker_available):
            return None
        image, error = await self._image(runtime, manifest)
        if error:
            return AppTrial(installed=_blame(error), error=_errors(error))

        trial = AppTrial(installed=True)
        workdir = _RUNTIMES[runtime].workdir
        sandbox = DockerSandbox(image, **_RUNTIMES[runtime].limits)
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
                timeout_s=_RUNTIMES[runtime].timeout_s,
            )
            text = f"{err}\n{out}".strip()
            blocked = code != 0 and bool(_NO_NETWORK.search(text))
            trial.outcomes.append(CommandOutcome(code, text[-3000:], needs_network=blocked))
        return trial

    async def _image(self, runtime: str, manifest: str, extra: str = "") -> tuple[str, str]:
        """Return (image with *manifest* installed, error). It is kept for later runs.

        *extra* holds more lines for the Dockerfile.
        """
        dockerfile = _RUNTIMES[runtime].dockerfile + extra
        manifest_name = _RUNTIMES[runtime].manifest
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


def _write(root: Path, files: Mapping[str, str]) -> None:
    for path, text in files.items():
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8", newline="\n")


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


def _pytest_summary(text: str) -> str:
    """Return the line with the counts. Warnings of plugins can come after it."""
    lines = text.splitlines()
    counted = re.compile(r"\d+ (?:passed|failed|errors?|skipped|deselected)\b.* in [\d.]+s")
    found = next((line for line in reversed(lines) if counted.search(line)), "")
    return (found or (lines[-1] if lines else "")).strip("= ")


def _count(pattern: str, text: str) -> int:
    found = re.findall(pattern, text, re.M)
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
