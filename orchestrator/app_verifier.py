"""
AppVerifier — verifies a generated app by running local tests and Docker checks.
Author: Georgios-Chrysovalantis Chatzivantsidis

A model wrote the app and nobody has read it, so its code runs in Docker only, never
directly on this computer. Without Docker the app is reported as not checked.

verify_local():
  1. Install requirements.txt or package.json in an image
  2. Run test_command (pytest by default), without network access
  3. Start the app with run_command: a server must keep running, any other app may
     also finish with exit code 0. A JavaScript app is built instead.

verify_docker():
  1. Check docker is available (docker info)
  2. Generate a minimal Dockerfile if one doesn't exist
  3. docker build
  4. docker run, without network access: a server must keep running
"""

from __future__ import annotations

import json
import logging
import subprocess
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from orchestrator.domain.sync_bridge import run_to_end

if TYPE_CHECKING:
    from orchestrator.app_detector import AppProfile
    from orchestrator.domain.ports import CommandOutcome, ProjectProbePort

logger = logging.getLogger(__name__)

_DOCKER_BUILD_TIMEOUT = 900  # seconds: it installs the app's libraries
_START_WAIT = 10  # seconds after which an app that still runs has started
_STILL_RUNNING = 124  # exit code of the "timeout" command
# What generated tests need beyond the app's own libraries.
_TEST_LIBRARIES = ("pytest>=8.0.0", "pytest-asyncio", "httpx")


@dataclass
class VerifyReport:
    """Report from AppVerifier verification steps."""

    local_install_ok: bool = False
    tests_passed: bool = False
    startup_ok: bool = True  # default True; only set False if startup actually fails
    docker_build_ok: bool = False
    docker_run_ok: bool = False
    errors: list[str] = field(default_factory=list)
    not_checked: str = ""  # why the app was not, or not fully, tried out

    @property
    def success(self) -> bool:
        """True if the relevant verification checks passed.

        verify_local() only sets local_install_ok/tests_passed/startup_ok.
        verify_docker() only sets docker_build_ok/docker_run_ok.
        This property checks whichever fields were actually exercised:
        - If docker fields were set → docker report → check docker flags only.
        - Otherwise → local report → check local flags.
        """
        if self.docker_build_ok or self.docker_run_ok:
            # Docker verify report — only docker flags matter here.
            # Local flags are checked separately via the local_verify report.
            return self.docker_build_ok and self.docker_run_ok
        return self.local_install_ok and self.tests_passed and self.startup_ok


class AppVerifier:
    """
    Verifies a generated app by running local tests and optional Docker checks.

    *probe* runs the app's commands in isolation; the default one uses Docker.
    """

    def __init__(self, probe: ProjectProbePort | None = None) -> None:
        self._probe = probe

    _JS_APP_TYPES = frozenset(
        {"nextjs", "react-fastapi", "html", "react-ts", "react-js", "vue-ts", "threejs"}
    )
    # These do their work and exit; only a server must still be running.
    _RUN_ONCE_APP_TYPES = frozenset({"cli", "script", "library", "generic"})

    def verify_local(self, output_dir: Path, profile: AppProfile) -> VerifyReport:
        """
        Install the app, run its tests, and start it (or build it, for JavaScript).

        All of that happens in Docker. Blocks until it is done.
        """
        output_dir = Path(output_dir)
        report = VerifyReport()

        if profile.app_type == "static":
            # Nothing to install, test or start: a browser opens the page.
            report.local_install_ok = report.tests_passed = True
            report.startup_ok = (output_dir / "index.html").exists()
            if not report.startup_ok:
                report.errors.append("The site has no index.html")
            return report

        is_js = profile.app_type in self._JS_APP_TYPES
        manifest_file = output_dir / ("package.json" if is_js else "requirements.txt")
        manifest = manifest_file.read_text(encoding="utf-8") if manifest_file.exists() else ""
        if is_js and not manifest:
            report.errors.append("The app has no package.json")
            return report
        if is_js:
            # Given twice, the flag is an error in vitest.
            flag = "" if "passWithNoTests" in manifest else " -- --passWithNoTests"
            commands = [f"npm test{flag}", "npm run build"]
        else:
            manifest = "\n".join([*manifest.splitlines(), *_TEST_LIBRARIES]) + "\n"
            commands = [f"python -m {profile.test_command or 'pytest'}"]
            if profile.test_command and not profile.test_command.startswith("pytest"):
                commands = [profile.test_command]
            if profile.run_command:
                commands.append(f"timeout {_START_WAIT} {profile.run_command}")

        trial = run_to_end(
            self._get_probe().run_commands(
                output_dir, "node" if is_js else "python", manifest, commands
            )
        )
        if trial is None:
            report.not_checked = "Docker is not running, and generated code runs only in Docker"
        elif trial.installed is None:
            report.not_checked = f"its libraries could not be installed: {trial.error[-300:]}"
        elif not trial.installed:
            report.errors.append(f"Install failed: {trial.error[-300:]}")
        if report.not_checked or report.errors:
            logger.warning("%s", report.not_checked or report.errors[0])
            return report
        assert trial is not None  # nosec B101 - for the type checker

        report.local_install_ok = True
        tests, *start = trial.outcomes
        report.tests_passed = tests.code == 0
        if tests.needs_network:
            report.not_checked = "its tests need the network"
        elif not report.tests_passed:
            report.errors.append(f"Tests failed: {tests.output[-500:]}")
        if start:
            report.startup_ok = self._started(start[0], profile.app_type)
            if start[0].needs_network:
                report.not_checked = "it needs the network to build or start"
            elif not report.startup_ok:
                what = "npm run build failed" if is_js else "App exited immediately"
                report.errors.append(f"{what} with code {start[0].code}: {start[0].output[-500:]}")
        return report

    def _get_probe(self) -> ProjectProbePort:
        if self._probe is None:
            from orchestrator.engine_core.container import build_project_probe

            self._probe = build_project_probe()
        return self._probe

    def _started(self, outcome: CommandOutcome, app_type: str) -> bool:
        """Return True when the way that the start (or build) ended is right for the app."""
        if outcome.code == 0:
            return app_type in self._JS_APP_TYPES | self._RUN_ONCE_APP_TYPES
        if outcome.code == _STILL_RUNNING:
            return app_type not in self._JS_APP_TYPES
        # A command-line program that asks for an argument works.
        return outcome.code == 2 and app_type == "cli" and "usage:" in outcome.output.lower()

    def verify_docker(self, output_dir: Path, profile: AppProfile) -> VerifyReport:
        """
        Run Docker verification:
        1. Check docker is available
        2. Generate Dockerfile if not present
        3. docker build
        4. docker run
        """
        output_dir = Path(output_dir)
        report = VerifyReport()

        # ── Step 1: Check Docker is available ─────────────────────────────────
        docker_info = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
        )
        if docker_info.returncode != 0:
            report.errors.append(f"Docker not available: {docker_info.stderr[:100]}")
            logger.warning("Docker not available — skipping Docker verification")
            return report

        # ── Step 2: Generate Dockerfile if not present ────────────────────────
        dockerfile = output_dir / "Dockerfile"
        if not dockerfile.exists():
            self._generate_dockerfile(output_dir, profile)

        # ── Step 3: docker build ───────────────────────────────────────────────
        image_tag = "app-builder-verify:latest"
        build_result = subprocess.run(
            ["docker", "build", "-t", image_tag, str(output_dir)],
            capture_output=True,
            text=True,
            timeout=_DOCKER_BUILD_TIMEOUT,
        )
        if build_result.returncode == 0:
            report.docker_build_ok = True
            logger.debug("Docker build succeeded")
        else:
            report.docker_build_ok = False
            report.errors.append(f"Docker build failed: {build_result.stderr[:200]}")
            logger.warning("Docker build failed")
            return report

        # ── Step 4: docker run ─────────────────────────────────────────────────
        container = f"app-builder-verify-{uuid.uuid4().hex}"
        limits = ["--network=none", "--cap-drop=ALL", "--pids-limit=256", "--memory=1g"]
        try:
            run_result = subprocess.run(
                ["docker", "run", "--rm", "--name", container, *limits, image_tag],
                capture_output=True,
                text=True,
                timeout=_START_WAIT,
            )
            report.docker_run_ok = run_result.returncode == 0
            if not report.docker_run_ok:
                report.errors.append(f"Docker run failed: {run_result.stderr[:200]}")
                logger.warning("Docker run failed")
        except subprocess.TimeoutExpired:
            report.docker_run_ok = True  # still running: a server that started
        finally:
            subprocess.run(["docker", "rm", "--force", container], capture_output=True)

        return report

    def _generate_dockerfile(self, output_dir: Path, profile: AppProfile) -> None:
        """Generate a minimal Dockerfile for the app.

        Deliberately NOT the shared ``DockerEmitter`` (Phase 7 P-4 wired it
        here, and that wiring was dropped on replant): this module is a root
        module, so importing an infrastructure adapter directly breaks the
        "Root modules must not import infrastructure" contract. This Dockerfile
        is a throwaway used only to smoke-test build/run; the image that ships
        is emitted by DockerEmitter in project_mgmt/assembler.py. Re-wire once
        this module moves out of the root package.
        """
        run_cmd = profile.run_command or "python main.py"
        dockerfile_content = (
            "FROM python:3.11-slim\n"
            "WORKDIR /app\n"
            "COPY requirements.txt* ./\n"
            "RUN pip install --no-cache-dir -r requirements.txt || true\n"
            "COPY . .\n"
            f"CMD {json.dumps(run_cmd.split())}\n"
        )
        (output_dir / "Dockerfile").write_text(dockerfile_content, encoding="utf-8")
        logger.debug("Generated Dockerfile")
