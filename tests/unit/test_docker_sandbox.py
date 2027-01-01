"""The Docker sandbox stops what it started (DA-53)."""

from __future__ import annotations

import asyncio
import subprocess

import pytest

from orchestrator.infrastructure import sandboxes
from orchestrator.infrastructure.sandboxes import docker_sandbox
from orchestrator.infrastructure.sandboxes.docker_sandbox import DockerSandbox

IMAGE = "python:3.12-slim"


class _Process:
    """Stands in for the docker CLI. `docker run` hangs; anything else ends at once."""

    returncode = 0

    def __init__(self, hangs: bool) -> None:
        self._ended = asyncio.Event()
        if not hangs:
            self._ended.set()

    async def communicate(self):
        await self._ended.wait()
        return b"", b""

    async def wait(self):
        await self._ended.wait()
        return self.returncode

    def kill(self):
        self._ended.set()


@pytest.fixture
def docker(monkeypatch):
    """Record each docker command instead of running it."""
    commands: list[list[str]] = []

    async def start(*argv, **_kwargs):
        commands.append(list(argv))
        return _Process(hangs=argv[1] == "run")

    monkeypatch.setattr(docker_sandbox.asyncio, "create_subprocess_exec", start)
    return commands


def _name(run: list[str]) -> str:
    return run[run.index("--name") + 1]


@pytest.mark.unit
async def test_timeout_removes_the_container(docker, tmp_path):
    result = await DockerSandbox(IMAGE).exec(["sleep", "9"], cwd=tmp_path, timeout_s=0.01)

    assert result == (-1, "", "Timeout after 0.01s")
    assert docker[1:] == [["docker", "rm", "--force", _name(docker[0])]]


@pytest.mark.unit
async def test_cancellation_removes_the_container(docker, tmp_path):
    task = asyncio.create_task(
        DockerSandbox(IMAGE).exec(["sleep", "9"], cwd=tmp_path, timeout_s=60)
    )
    while not docker:
        await asyncio.sleep(0)
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert docker[1:] == [["docker", "rm", "--force", _name(docker[0])]]


@pytest.mark.unit
async def test_each_run_has_its_own_name(docker, tmp_path):
    sandbox = DockerSandbox(IMAGE)
    for _ in range(2):
        await sandbox.exec(["sleep", "9"], cwd=tmp_path, timeout_s=0.01)

    runs = [c for c in docker if c[1] == "run"]
    assert _name(runs[0]) != _name(runs[1])


@pytest.mark.unit
async def test_python_does_not_write_bytecode(docker, tmp_path):
    """The workspace is read-only."""
    await DockerSandbox(IMAGE).exec(["python"], cwd=tmp_path, timeout_s=0.01)

    assert "PYTHONDONTWRITEBYTECODE=1" in docker[0]


@pytest.mark.unit
@pytest.mark.parametrize("image, warned", [(None, True), ("has-pytest:1", False)])
def test_an_image_without_pytest_is_named_in_the_log(monkeypatch, caplog, image, warned):
    monkeypatch.setattr(sandboxes, "_docker_available", lambda: True)
    monkeypatch.delenv("ORCH_SANDBOX_IMAGE", raising=False)
    if image:
        monkeypatch.setenv("ORCH_SANDBOX_IMAGE", image)

    with caplog.at_level("WARNING", logger=sandboxes.__name__):
        sandboxes.resolve_sandbox(tier="docker")

    assert ("ORCH_SANDBOX_IMAGE" in caplog.text) is warned


def _image_is_here() -> bool:
    try:
        found = subprocess.run(
            ["docker", "image", "inspect", IMAGE], capture_output=True, timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return found.returncode == 0


@pytest.mark.integration
async def test_no_container_outlives_a_real_timeout(tmp_path, monkeypatch):
    if not _image_is_here():
        pytest.skip(f"needs Docker and a local {IMAGE}")
    monkeypatch.setattr(docker_sandbox.uuid, "uuid4", lambda: _Named(tmp_path.name))

    started = await DockerSandbox(IMAGE).exec(
        ["python", "-c", "import time; time.sleep(30)"], cwd=tmp_path, timeout_s=5
    )

    listed = subprocess.run(
        ["docker", "ps", "--all", "--quiet", "--filter", f"name={tmp_path.name}"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert started[0] == -1
    assert (listed.returncode, listed.stdout) == (0, "")


class _Named:
    def __init__(self, name: str) -> None:
        self.hex = name
