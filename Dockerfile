# syntax=docker/dockerfile:1
# Tarjama AI — CPU-only container for the selected original MarianMT model.
FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    HF_HUB_DISABLE_TELEMETRY=1

WORKDIR /app

# Required by parts of the PyTorch runtime; install no compiler toolchain.
RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Layer dependencies separately from the app for faster subsequent rebuilds.
COPY requirements-api.txt ./

# Install PyTorch from its CPU-only wheel index; avoid huge CUDA dependencies.
# The second install sees torch already installed and does not replace it.
RUN python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.3,<3" \
    && python -m pip install -r requirements-api.txt \
    && python -m pip check

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /home/appuser/.cache/huggingface \
    && chown -R appuser:appuser /home/appuser/.cache

# Only the production application is copied; no user datasets or experiments.
COPY --chown=appuser:appuser app/ ./app/
USER appuser

EXPOSE 8000

# This is a server liveness probe, NOT a model-readiness check.
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)" || exit 1

# One worker to avoid loading multiple 76.8M-parameter model copies.
# Do not use --reload inside the container.
CMD ["python", "-m", "uvicorn", "app.ui:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
