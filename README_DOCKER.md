# Tarjama AI — Docker packaging (Stage 6)

This adds Docker support to the **existing** `tarjama-ai` project. It does not
replace the tested backend (`app/main.py`, `app/service.py`, `app/schemas.py`) or
website (`app/ui.py`, `app/web/`). It runs the selected **original** pretrained
`Helsinki-NLP/opus-mt-en-ar` using CPU PyTorch in a Linux container.

## Prerequisites

- Docker Desktop for Windows, running in **Linux containers** mode with the **WSL 2** backend
  (official setup: https://docs.docker.com/desktop/setup/install/windows-install/).
- Windows PowerShell in the root `tarjama-ai` directory, where `app/` and
  `requirements-api.txt` exist. Docker Desktop should have several GB of memory
  and disk space available (PyTorch and model dependencies are substantial).
- Internet access for the initial Docker image build and first Hugging Face
  model download. The model is public; no Hugging Face token is required.

## Installation

1. Stop the local Uvicorn process (`Ctrl+C`) so port 8000 is available.
2. Merge the contents of `tarjama-docker-stage6.zip` into your existing project
   **root**, alongside `requirements-api.txt`. Do not extract into an extra nested
   `tarjama_docker_stage6` folder.
3. Open Docker Desktop and wait until its engine is running.
4. In PowerShell, run these **one command at a time**:

   ```powershell
   docker --version
   ```
   ```powershell
   docker compose version
   ```
   ```powershell
   docker compose up --build -d
   ```
   ```powershell
   docker compose ps
   ```

5. Open http://127.0.0.1:8000/app. API docs are at http://127.0.0.1:8000/docs.

6. To test the actual model and website together, run in the same project root:

   ```powershell
   python docker_smoke_test.py
   ```

   The first request may take considerably longer because `app/service.py`
   downloads and initializes MarianMT. Subsequent requests reuse the in-memory
   model. In the browser, try a second short translation to measure warm latency.

## Monitoring, stopping, and common issues

- Show app logs: `docker compose logs -f web` (Ctrl+C stops following logs only).
- Stop containers without deleting model cache: `docker compose down`.
- Restart: `docker compose up -d`.
- When modifying `app/` or dependencies, rebuild: `docker compose up --build -d`.
- **Do not use `docker compose down -v`** unless you intentionally want to
  delete the named cache volume; doing so forces the model to download again.
- If `docker` is not recognized, install Docker Desktop, restart PowerShell,
  and confirm Docker Desktop is running.
- If an error says port 8000 is already in use, stop your locally running
  `uvicorn` process or another service bound to port 8000.
- If image build fails on network or downloads, inspect the entire error. This
  Docker setup fetches CPU-only PyTorch from the official PyTorch CPU wheel
  index (`download.pytorch.org`), and other packages from PyPI.
- If the service responds but the first translation hangs, use
  `docker compose logs -f web` to inspect any model download/error. A successful
  `/health` indicates HTTP liveness only; its `model_loaded` flag may still be
  `false` before the first translation.
- If the container exits or gets killed, check Docker Desktop resource limits
  and `docker compose logs web`; the model and PyTorch require significant RAM.

## Design decisions / limitations

- `.dockerignore` is an **allowlist**: it sends only `app/` and
  `requirements-api.txt` into the Docker build context. It does not upload
  `.venv/`, datasets, checkpoints, evaluation files, notebooks, or Git metadata.
- The container runs as a non-root user, binds to localhost only, uses one
  Uvicorn worker, and avoids development `--reload`.
- The `hf_cache` named volume keeps the Hugging Face model download across
  restarts. The first call after each **new process** still loads weights from
  disk into RAM; caching files does not eliminate that in-memory cold start.
- This is **local containerization**, not a hardened internet deployment.
  Before deploying publicly, add request limits, operational monitoring,
  startup/readiness strategy, and rate limiting; review privacy and licensing.
- The service intentionally keeps using the **original pretrained model**;
  the project's custom GRU/Transformer and fine-tuned checkpoints remain
  documented research experiments, not runtime dependencies.
- The Docker build itself must be tested on a machine with Docker; this package
  was checked structurally and against the existing offline API/UI tests.
