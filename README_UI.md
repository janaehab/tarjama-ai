# Tarjama AI — Web interface (Stage 5)

This additive package is compatible with the existing FastAPI backend. It does **not** replace or overwrite `app/main.py`, `app/service.py`, `app/schemas.py`, or existing tests. It adds a standalone web entrypoint and static website.

## Install on Windows

1. Stop the running Uvicorn server with `Ctrl+C` in the terminal running it.
2. Extract `tarjama-ui-stage5.zip` into the root of your existing `tarjama-ai` project folder, **merging** the `app/` and `tests/` folders. The archive's paths should produce `app/ui.py` and `app/web/index.html` directly under your project.
3. Activate your `.venv` if needed.
4. Run the tests:

   ```powershell
   python -m pytest tests/test_api.py tests/test_service.py tests/test_frontend.py -q
   ```

5. Start the *web-enabled* app (note `app.ui:app`, not `app.main:app`):

   ```powershell
   python -m uvicorn app.ui:app --reload
   ```

6. Open **http://127.0.0.1:8000/app**.

Your existing `/docs`, `/health` and `POST /translate` remain available. The current `/` route still returns JSON for backward compatibility. The frontend is served by the **same** FastAPI process as the API, so no CORS configuration or Node/React setup is necessary.

## Features

- Responsive side-by-side English input and Arabic output, stacked on phones.
- RTL Arabic display, language labels, input length indicator, and three example prompts.
- Copy translation button, clear button, Ctrl+Enter keyboard shortcut.
- Pending, error, and success states, including measured inference latency.
- No third-party CDN or JavaScript dependencies; no user text saved by frontend.

## Notes

- The first request in a fresh Python process may be slower because the model is loaded into memory; later requests reuse the cached model.
- API limit: 2,000 characters and 256 source model tokens, no silent input truncation.
- `app.ui:app` keeps all original API endpoints but adds `/app` and the `/app/assets/*` files.
- This is a local development UI. Review security, rate limiting, logging, deployment and accessibility before releasing publicly.
