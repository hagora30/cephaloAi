FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    CEPHALOAI_CHECKPOINT=/models/best_weights.pt \
    CEPHALOAI_LOG_DIR=/logs

WORKDIR /app

# CPU-only PyTorch keeps the image small; a single image runs in a couple of seconds on CPU.
# The extras in pyproject.toml do not include torch/timm, so they are installed explicitly.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install timm

COPY pyproject.toml README.md ./
COPY src ./src
COPY ui ./ui
RUN pip install ".[serve]"

# Weights are NOT baked into the image: mount them at /models (see docker-compose.yml).
RUN useradd --create-home appuser && mkdir -p /logs && chown appuser /logs
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request, sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

CMD ["uvicorn", "ui.server:app", "--host", "0.0.0.0", "--port", "8000"]
