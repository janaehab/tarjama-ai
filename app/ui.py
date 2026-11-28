"""Serve the Tarjama frontend without changing the existing FastAPI API.

Run: python -m uvicorn app.ui:app --reload
Open: http://127.0.0.1:8000/app
The original /translate, /docs and /health remain available.
"""
from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .main import app

_WEB = Path(__file__).resolve().parent / "web"
app.mount("/app/assets", StaticFiles(directory=str(_WEB / "assets")), name="web-assets")


@app.get("/app", include_in_schema=False)
def frontend():
    return FileResponse(
        _WEB / "index.html",
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )
