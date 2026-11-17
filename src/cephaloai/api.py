from __future__ import annotations

import io
import os
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image, UnidentifiedImageError

import cephaloai
from cephaloai.inference import Predictor, analyze_image

MAX_BATCH_FILES = 10
PixelSize = Annotated[
    float | None,
    Form(gt=0, le=5, description="Image pixel size in mm. Omit it and mm values are null."),
]


@dataclass
class Service:
    predictor: Predictor | None = None
    error: str | None = None
    max_upload_bytes: int = 25 * 1024 * 1024
    lock: threading.Lock = field(default_factory=threading.Lock)


def _service(request: Request) -> Service:
    service: Service = request.app.state.service
    return service


def _ready(request: Request) -> tuple[Service, Predictor]:
    service = _service(request)
    if service.predictor is None:
        raise HTTPException(status_code=503, detail=f"model not loaded: {service.error}")
    return service, service.predictor


def _read_image(upload: UploadFile, limit: int) -> Image.Image:
    data = upload.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"file larger than the {limit} byte limit")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="the file is not a readable image") from None
    return image


def create_app(checkpoint: Path | None = None, max_upload_bytes: int | None = None) -> FastAPI:
    path = checkpoint or Path(os.environ.get("CEPHALOAI_CHECKPOINT", "models/best_weights.pt"))
    limit = max_upload_bytes or int(float(os.environ.get("CEPHALOAI_MAX_UPLOAD_MB", "25")) * 2**20)
    device = os.environ.get("CEPHALOAI_DEVICE") or None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = Service(max_upload_bytes=limit)
        try:
            service.predictor = Predictor(path, device)
        except Exception as error:  # the service must still start and report why via /health
            service.error = f"{type(error).__name__}: {error}"
        app.state.service = service
        yield

    app = FastAPI(
        title="CephaloAI",
        version=cephaloai.__version__,
        description=(
            "Automated cephalometric landmark detection and landmark-based tracing. "
            "Research prototype, not a medical device."
        ),
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request, response: Response) -> dict[str, Any]:
        service = _service(request)
        if service.predictor is None:
            response.status_code = 503
            return {
                "status": "unavailable",
                "model_loaded": False,
                "error": service.error,
                "version": cephaloai.__version__,
            }
        return {
            "status": "ok",
            "model_loaded": True,
            "model_epoch": service.predictor.epoch,
            "checkpoint": service.predictor.checkpoint.name,
            "device": service.predictor.device,
            "version": cephaloai.__version__,
        }

    @app.post("/predict")
    def predict(
        request: Request,
        file: Annotated[UploadFile, File(description="lateral cephalogram (png, jpg, bmp)")],
        pixel_size_mm: PixelSize = None,
    ) -> dict[str, Any]:
        """Landmarks (original pixels, with confidence), measurements and warnings as JSON."""
        service, predictor = _ready(request)
        started = time.perf_counter()
        image = _read_image(file, service.max_upload_bytes)
        with service.lock:
            record, _ = analyze_image(predictor, image, file.filename or "upload", pixel_size_mm)
        record["processing_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return record

    @app.post("/trace")
    def trace(
        request: Request,
        file: Annotated[UploadFile, File(description="lateral cephalogram (png, jpg, bmp)")],
        pixel_size_mm: PixelSize = None,
    ) -> Response:
        """The tracing picture (PNG): landmarks, reference lines and the measurement panel."""
        service, predictor = _ready(request)
        image = _read_image(file, service.max_upload_bytes)
        with service.lock:
            _, tracing = analyze_image(predictor, image, file.filename or "upload", pixel_size_mm)
        buffer = io.BytesIO()
        tracing.save(buffer, format="PNG")
        return Response(content=buffer.getvalue(), media_type="image/png")

    @app.post("/predict/batch")
    def predict_batch(
        request: Request,
        files: Annotated[list[UploadFile], File(description=f"up to {MAX_BATCH_FILES} images")],
        pixel_size_mm: PixelSize = None,
    ) -> dict[str, Any]:
        """Like /predict for several images; a bad file yields an error entry, not a failure."""
        service, predictor = _ready(request)
        if len(files) > MAX_BATCH_FILES:
            raise HTTPException(status_code=413, detail=f"at most {MAX_BATCH_FILES} files")
        results: list[dict[str, Any]] = []
        for upload in files:
            name = upload.filename or "upload"
            try:
                image = _read_image(upload, service.max_upload_bytes)
                with service.lock:
                    record, _ = analyze_image(predictor, image, name, pixel_size_mm)
                results.append(record)
            except HTTPException as error:
                results.append({"image": name, "error": error.detail})
        return {"results": results}

    return app


app = create_app()
