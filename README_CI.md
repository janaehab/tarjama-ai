# Tarjama AI — GitHub Actions CI (Stage 7)

The repository's GitHub Actions workflow is `.github/workflows/ci.yml`.
It is designed for the **existing** Tarjama AI FastAPI + MarianMT + website
project; it does not alter `app/`, the model configuration, or Dockerfiles.

## What GitHub automatically checks

On each push and pull request (or when manually launched from **Actions**):

1. **Python tests (Ubuntu, Python 3.12)**: Installs CPU-only PyTorch and
   API/test dependencies, checks Python syntax, and runs the existing 11
   offline API / model-service / frontend tests. No model weights are fetched.
2. **Docker (after tests pass)**: Builds the image using the existing
   `Dockerfile`, runs it locally in the GitHub runner, tests `/health`, `/app`,
   and both frontend assets. **No real translation is run in CI**: the
   MarianMT download / cold start is intentionally excluded. You already
   tested real inference on your Windows machine using `docker_smoke_test.py`.

The Docker job can be noticeably slower because the hosted runner must download
its base image, CPU-only PyTorch, and packages. This workflow validates a Docker
**build**, not deployment or a registry push. No Hugging Face or GitHub secret
is needed for this public-model demo.

## Add to the existing project on Windows

1. Extract `tarjama-ci-stage7.zip` into the **root** of your existing
   `tarjama-ai` project, merging the `.github` folder with any existing files.
   Don't create a nested `tarjama_ci_stage7` directory.
2. Inspect `.gitignore` in the project root. If it already exists, **merge the
   rules** from `.gitignore.tarjama.example` into it. If it does not exist,
   rename `.gitignore.tarjama.example` to `.gitignore`. Do not overwrite
   existing .gitignore rules without reviewing them.
3. Confirm that `.github/workflows/ci.yml` exists at the exact path shown.
4. Run locally (with `.venv` activated):

   ```powershell
   python -m pytest -q tests/test_api.py tests/test_service.py tests/test_frontend.py
   ```

5. Before any GitHub push, inspect staged files so that you **do not upload**
   raw OPUS pairs, token files, secrets, checkpoints, `.venv/`, or large archives.
   If Git is already initialized:

   ```powershell
   git status --short
   ```

   And, after you have staged files:

   ```powershell
   git diff --cached --stat
   ```

   Note: `.gitignore` does **not** untrack files previously committed to Git.
   If such files were committed, remove them from Git's index and rotate any
   leaked credentials before publishing.

6. After publishing the repository to GitHub and pushing the workflow, visit
   the **Actions** tab, select **Tarjama AI CI**, and inspect the run.
   A green run means both the offline test suite and Docker build passed.

## Why the CI environment is separate

The local Windows `.venv` contains extra research packages, including
`datasets`, whose version may conflict with the API's Hugging Face dependency
range. CI installs the API requirements in a fresh Python environment, so it
can test the deployable application independently. Avoid installing research
and production environments together if their dependencies conflict.

## What CI deliberately does not claim

- It does not certify the quality of Arabic translations; quality was measured
  in the separate validation/test experiments.
- It does not test cold-start or warm inference timings.
- It does not deploy the app or publish an image.
- It is not a substitute for the real local Docker smoke test you passed.
