"""The script that starts servers next to a project, and then runs a command. In Docker only."""

from __future__ import annotations

from ...domain.project_services import REDIS, SERVICES

# Takes the server out of its official image. It is part of the project's own image then,
# so the code still runs without any network: it finds the server on localhost.
PROVIDED = {
    REDIS.name: f"COPY --from={REDIS.image} /usr/local/bin/redis-server /usr/local/bin/redis-server\n"
}
LABELS = {service.name: service.label for service in SERVICES}

WITH_SERVICES_NAME = "_with_services.py"
SERVICE_LINE = "SERVICE"
# Prints "SERVICE redis used", "unused" or "missing" after the output of the command.
WITH_SERVICES = f"""
import re, socket, subprocess, sys, time


def ask(command):
    with socket.create_connection(("127.0.0.1", {REDIS.port}), timeout=5) as link:
        link.sendall(command + b"\\r\\n")
        text = b""
        while not (text.startswith(b"+") or b"total_connections_received:" in text):
            part = link.recv(65536)
            if not part:
                break
            text += part
        return text.decode()


log = open("/tmp/redis.log", "w")
server = subprocess.Popen(
    ["redis-server", "--port", "{REDIS.port}", "--bind", "127.0.0.1", "--save", "", "--appendonly", "no",
     "--dir", "/tmp"],
    stdout=log, stderr=log,
)
ready = False
for _ in range(100):
    try:
        ready = "PONG" in ask(b"PING")
    except OSError:
        ready = False
    if ready or server.poll() is not None:
        break
    time.sleep(0.1)
code = subprocess.run(sys.argv[1:]).returncode
state = "missing"
if ready:
    try:
        text = ask(b"INFO stats")
        # Two connections are from this script: the ping and this question.
        state = "used" if int(re.search(r"received:(\\d+)", text)[1]) > 2 else "unused"
    except (OSError, TypeError):
        state = "used"  # the project stopped the server, so it reached it
server.kill()
sys.stdout.flush()
print("\\n{SERVICE_LINE} {REDIS.name}", state, flush=True)
sys.exit(code)
"""
