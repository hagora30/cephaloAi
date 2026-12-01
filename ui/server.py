"""Serve the CephaloAI web interface alongside the inference API."""

from pathlib import Path

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from cephaloai.api import app

UI_DIR = Path(__file__).parent
STATIC_DIR = UI_DIR / "static"

app.mount("/assets", StaticFiles(directory=STATIC_DIR), name="ui-assets")


@app.get("/", include_in_schema=False)
def interface() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")
