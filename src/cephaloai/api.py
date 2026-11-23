from __future__ import annotations

import io
import logging
import os
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from PIL import Image, UnidentifiedImageError

import cephaloai
from cephaloai.inference import Predictor, analyze_image
from cephaloai.monitoring import RequestLogger, percentile

MAX_BATCH_FILES = 10
MONITORED = frozenset({"/predict", "/trace", "/predict/batch"})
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
    monitor: RequestLogger = field(default_factory=lambda: RequestLogger(None))
    latencies: deque[float] = field(default_factory=lambda: deque(maxlen=500))
    requests: int = 0
    failures: int = 0
    log_failed: bool = False


def _service(request: Request) -> Service:
    service: Service = request.app.state.service
    return service


def _ready(request: Request) -> tuple[Service, Predictor]:
    service = _service(request)
    if service.predictor is None:
        raise HTTPException(status_code=503, detail=f"model not loaded: {service.error}")
    return service, service.predictor


def _note(request: Request, record: dict[str, Any]) -> None:
    """Remember per-image monitoring data for the request logger (never names or pixels)."""
    if not hasattr(request.state, "images"):
        request.state.images = []
    # Without a pixel size the only warning is the "not provided" notice: not a plausibility issue.
    plausibility = len(record["warnings"]) if record["pixel_size_mm"] is not None else 0
    request.state.images.append(
        {
            "width": record["width"],
            "height": record["height"],
            "pixel_size_provided": record["pixel_size_mm"] is not None,
            "n_warnings": plausibility,
            **record["diagnostics"],
        }
    )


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


def create_app(
    checkpoint: Path | None = None,
    max_upload_bytes: int | None = None,
    log_dir: Path | None = None,
) -> FastAPI:
    path = checkpoint or Path(os.environ.get("CEPHALOAI_CHECKPOINT", "models/best_weights.pt"))
    env_log_dir = os.environ.get("CEPHALOAI_LOG_DIR")
    directory = log_dir or (Path(env_log_dir) if env_log_dir else None)
    limit = max_upload_bytes or int(float(os.environ.get("CEPHALOAI_MAX_UPLOAD_MB", "25")) * 2**20)
    device = os.environ.get("CEPHALOAI_DEVICE") or None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        service = Service(max_upload_bytes=limit, monitor=RequestLogger(directory))
        logging.getLogger("uvicorn.error").info(
            "request logging %s",
            f"enabled in {directory}" if directory else "DISABLED (set CEPHALOAI_LOG_DIR)",
        )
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

    @app.middleware("http")
    async def record_request(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        started = time.perf_counter()
        response = await call_next(request)
        service: Service | None = getattr(request.app.state, "service", None)
        if service is not None and request.url.path in MONITORED:
            latency = round((time.perf_counter() - started) * 1000, 1)
            service.requests += 1
            if response.status_code >= 400:
                service.failures += 1
            else:
                service.latencies.append(latency)
            entry = {
                "endpoint": request.url.path,
                "status": response.status_code,
                "latency_ms": latency,
                "images": getattr(request.state, "images", []),
            }
            try:
                service.monitor.log(entry)
            except (OSError, ValueError) as error:  # monitoring must never break a request...
                if not service.log_failed:  # ...but it must not fail silently either
                    service.log_failed = True
                    logging.getLogger("uvicorn.error").warning("request logging failed: %r", error)
        return response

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

    @app.get("/stats")
    def stats(request: Request) -> dict[str, Any]:
        """Counts and latency percentiles over the most recent successful requests."""
        service = _service(request)
        latencies = list(service.latencies)
        return {
            "requests": service.requests,
            "failures": service.failures,
            "request_logging": service.monitor.directory is not None and not service.log_failed,
            "window": len(latencies),
            "latency_ms": {
                "p50": percentile(latencies, 50),
                "p95": percentile(latencies, 95),
                "max": round(max(latencies), 1) if latencies else None,
            },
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
        _note(request, record)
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
            record, tracing = analyze_image(
                predictor, image, file.filename or "upload", pixel_size_mm
            )
        _note(request, record)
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
                _note(request, record)
                results.append(record)
            except HTTPException as error:
                results.append({"image": name, "error": error.detail})
        return {"results": results}

    return app


app = create_app()
