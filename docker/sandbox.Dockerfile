# Restricted prebuilt runtime image for P4/M1 Option A execution.
# Build from repository root:
#   docker build -f docker/sandbox.Dockerfile -t agentic-automl-sandbox:latest .

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --no-cache-dir . \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin sandboxuser \
    && mkdir -p /sandbox/input /sandbox/output /sandbox/data \
    && chown -R 10001:10001 /app /sandbox

ENV PIP_NO_INDEX=1

USER 10001:10001

CMD ["python", "-m", "agentic_automl.sandbox.worker_entry", "--help"]
