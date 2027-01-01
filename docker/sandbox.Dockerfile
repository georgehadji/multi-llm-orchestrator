# Runs generated tests inside the Docker sandbox, which has no network: whatever
# the tests import must be installed here.
#
#   docker build -t orch-sandbox -f docker/sandbox.Dockerfile docker
#   ORCH_SANDBOX_IMAGE=orch-sandbox
FROM python:3.12-slim
RUN pip install --no-cache-dir \
    "pytest>=8.0,<9.0" \
    "pytest-asyncio>=0.21,<1.0" \
    "pytest-json-report>=1.5,<2.0"
