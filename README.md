<div align="center">
  <img src="ui/static/mark.svg" width="58" alt="CephaloAI mark">
  <h1>CephaloAI</h1>
  <p><strong>Landmark detection and tracing for lateral cephalograms</strong></p>
  <p>Research prototype · HRNet-W32 · FastAPI · DVC · MLflow</p>
</div>

<p align="center">
  <a href="https://github.com/hagora30/cephaloAi/actions/workflows/ci.yml"><img src="https://github.com/hagora30/cephaloAi/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
</p>

> **Research use only. Not a medical device.** CephaloAI has no clinical accuracy claim and has only been evaluated on the single-center Aariz dataset. Outputs require qualified human review.

<table align="center">
  <tr>
    <td align="center"><strong>29</strong><br>landmarks</td>
    <td align="center"><strong>15</strong><br>measurements</td>
    <td align="center"><strong>1.089 mm</strong><br>held-out test MRE</td>
    <td align="center"><strong>87.40%</strong><br>test SDR ≤ 2 mm</td>
  </tr>
</table>

<p align="center"><sub>Aariz official test split · 150 images · selected checkpoint epoch 59</sub></p>

<p align="center"><a href="#demo">Demo</a> · <a href="#evaluation">Evaluation</a> · <a href="#architecture">Architecture</a> · <a href="#run-locally">Run locally</a></p>

## What it does

CephaloAI takes a lateral cephalometric X-ray and returns **29 landmark coordinates with confidence scores**, **15 landmark-derived measurements**, plausibility warnings, and a rendered tracing. The web workspace uploads to the same FastAPI inference service used by the command line and Docker deployment.

Angles are calculated from predicted points. Distances in millimetres are returned as `null` unless the caller supplies the image pixel size; the service never guesses calibration. Tracing lines connect landmarks and are not bone or skin contours.

## Demo

This capture shows a real local image uploaded through the CephaloAI workspace and processed by the saved epoch-59 checkpoint. The overlay, measurements, model epoch, and processing time are returned by the running inference service; the displayed image is not a mockup. Pixel calibration was omitted, so millimetre distances are unavailable in this example.

<p align="center">
  <img src="ui/screenshots/analysis-workspace.jpg" alt="CephaloAI workspace after uploading a sample cephalogram, showing the predicted tracing and measurements" width="100%">
</p>

The example request produced 29 landmarks and 15 measurements in **1,765 ms** on CPU. This is one interactive request, not a benchmark. Use the download button in the UI to save the tracing PNG.

## Evaluation

The saved evaluation artifacts report results on the Aariz official split: 150 validation images and 150 held-out test images. The model uses an ImageNet-pretrained HRNet-W32 backbone with an FPN-style heatmap decoder, trained at 768 × 768 resolution. The selected checkpoint is epoch 59. The test split was not used for model selection.

| Split | Images | Landmark pairs | MRE (mm) | Error SD (mm) | SDR ≤ 2 mm | SDR ≤ 2.5 mm | SDR ≤ 3 mm | SDR ≤ 4 mm |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Test** | 150 | 4,350 | **1.089** | 1.408 | **87.40%** | 91.68% | 93.79% | 96.74% |
| Validation | 150 | 4,350 | 1.044 | 1.193 | 87.82% | 92.02% | 94.97% | 97.49% |

The **official** result includes all annotated landmark pairs. A separate clean calculation excludes the 7 test pairs flagged as contested by the project's annotation-quality rule: clean test MRE is **1.083 mm** across 4,343 pairs. Both versions are preserved in `outputs/eval_test/metrics.json`.

### Metric definition and protocol

Errors are Euclidean distances between predicted and reference landmark coordinates, mapped to the original image frame and converted to millimetres with each image's pixel size. **MRE** is the mean of those radial errors; the table also reports their standard deviation. **SDR** (successful detection rate) at threshold *d* is the percentage of evaluated landmarks whose error is at most *d* millimetres. The official metric includes every test landmark; the clean metric applies the saved contested-landmark mask. Device-specific rows use that clean mask. The test split was held out from model selection.

### Model and training configuration

| Setting | Value |
|---|---|
| Backbone and decoder | ImageNet-pretrained HRNet-W32 with 128-channel FPN-style heatmap decoder |
| Input and output | 768 × 768 grayscale input; 29 heatmaps at stride 4 |
| Training schedule | 60 epochs, batch size 4, seed 0 |
| Selected checkpoint | Epoch 59 (`outputs/baseline/best_weights.pt`) |
| Official test set | 150 images × 29 landmarks = 4,350 evaluated points |

The configuration is defined in `configs/baseline.yaml`; the evaluation artifacts are the source for the result tables above. They are ignored by Git, so reproduce them by running the commands below or obtain them from the project's experiment storage.

### Test results by imaging system

Performance varies across devices. Small device groups are especially uncertain.

<p align="center">
  <img src="docs/figures/test-device-performance.png" alt="Test mean radial error and successful detection rate within two millimetres by imaging system, with overall clean-test references" width="100%">
</p>

This figure is generated from the saved test metrics with `python scripts/plot_device_metrics.py`. It uses the clean annotation mask for device subgroups; dashed lines show the overall clean-test MRE and SDR at 2 mm.

| Device | Test images | MRE (mm) | SDR ≤ 2 mm |
|---|---:|---:|---:|
| Hyperion X5 | 21 | 0.425 | 99.51% |
| Smart3D | 9 | 0.431 | 99.62% |
| Veraviewepocs 2D | 26 | 0.667 | 96.29% |
| ProMax 2D | 6 | 1.047 | 88.51% |
| ProMax with ProTouch | 20 | 1.205 | 86.03% |
| ART Plus | 55 | 1.413 | 81.80% |
| Rotograph EVO | 13 | 1.873 | 68.28% |

The lowest observed per-landmark test MRE is Gn (0.444 mm); the highest are ramus (2.080 mm) and condylion (2.067 mm). These figures describe this dataset and split only. They do not establish performance on other clinics, populations, scanners, or clinical workflows.

## Architecture

```mermaid
flowchart LR
    A[Aariz images + annotations] --> B[Validate and build manifest]
    B --> C[DVC image cache]
    C --> D[Train HRNet-W32 + heatmap decoder]
    D --> E[Evaluate in mm and by device]
    D --> F[Checkpoint / MLflow registry]
    F --> G[FastAPI inference service]
    H[Browser workspace] --> G
    G --> I[Landmarks + measurements JSON]
    G --> J[Tracing PNG]
    G --> K[Request monitoring]
    K --> L[Drift report]
```

The UI lives in `ui/` and is served by `ui.server:app`; prediction, tracing, validation, and monitoring logic remain in the existing `src/cephaloai/` package. The interface calls `/predict` and `/trace`, displays the returned data, and does not implement a second inference path.

### Engineering notes

- **Input contract:** images are validated before inference; uploads are limited to 25 MB by default. Batch prediction accepts up to 10 images.
- **Landmark geometry:** predictions are mapped back to original-image pixel coordinates after 768 × 768 inference preprocessing.
- **Measurements:** 10 angles and 5 distances are computed from the 29 landmarks. Pixel calibration is explicit and optional.
- **Monitoring:** request logs store aggregate image diagnostics and timing, not image pixels or original file names. Enable logs with `CEPHALOAI_LOG_DIR`.
- **Reproducibility:** DVC defines manifest and image-cache stages; training and evaluation outputs are kept outside source control.
- **Deployment:** Docker runs the same FastAPI application and mounts model weights and logs as volumes.

## Run locally

Use Python 3.12 and install the inference dependencies:

```bash
conda create -n cephaloai python=3.12
conda activate cephaloai
pip install -e ".[train,serve]"
```

Place the trained checkpoint at `models/best_weights.pt`. From a completed local training run, for example:

```powershell
Copy-Item outputs/baseline/best_weights.pt models/best_weights.pt
```

Then start the service from the repository root:

```bash
uvicorn ui.server:app --host 127.0.0.1 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The health check is at `/health`; interactive API documentation is at `/docs`.

To use a checkpoint elsewhere, set `CEPHALOAI_CHECKPOINT` before starting the server. To select a device, set `CEPHALOAI_DEVICE` to `cpu` or an available PyTorch device. Docker Compose uses the default `models/best_weights.pt` mount and CPU inference:

```bash
docker compose up --build
```

### API examples

```bash
curl -F "file=@scan.png" -F "pixel_size_mm=0.1" http://127.0.0.1:8000/predict
curl -F "file=@scan.png" -F "pixel_size_mm=0.1" http://127.0.0.1:8000/trace -o tracing.png
```

| Route | Purpose |
|---|---|
| `GET /health` | Model and checkpoint status |
| `GET /stats` | Request counts and recent latency percentiles |
| `POST /predict` | Landmarks, measurements, warnings, and diagnostics as JSON |
| `POST /trace` | Landmark-derived tracing as PNG |
| `POST /predict/batch` | Per-image prediction results for up to 10 files |

## Train and evaluate

Training requires the Aariz dataset, which is not included in this repository. Download it from the dataset source and follow its terms. The standard pipeline is:

```bash
python -m cephaloai.data.validate data/aariz
python -m cephaloai.data.manifest data/aariz data/manifest.csv --contested-mm 10
python -m cephaloai.data.cache data/aariz data/manifest.csv data/images_768.npy --size 768
python -m cephaloai.train --config configs/baseline.yaml --out-dir outputs/baseline
python -m cephaloai.evaluate outputs/baseline/best_weights.pt --split test --out-dir outputs/eval_test
```

`dvc.yaml` defines the manifest and image-cache stages. The existing evaluation artifacts are available under `outputs/eval_test/` and `outputs/eval_valid/` in this working copy; both folders are ignored by Git, so they are not guaranteed to be present in a fresh clone.

## Repository map

```text
configs/                 Training configuration
data/                    Dataset and DVC-managed data (not committed)
models/                  Local inference checkpoints (not committed)
outputs/                 Generated results; evaluation and training artifacts are ignored
outputs/inference/       Example prediction JSON, CSV, and tracing outputs
src/cephaloai/           Model, data, training, evaluation, API, measurements, monitoring
tests/                   Unit, integration, and API tests
scripts/                 Image request utility and evaluation visualization
docs/figures/            Evaluation figure used in this README
ui/
  server.py              Combined web and inference application entry point
  static/                HTML, CSS, JavaScript, and SVG brand mark
  screenshots/           Actual UI capture for this README
Dockerfile               Container definition
docker-compose.yml        Local service configuration
dvc.yaml                  Data pipeline stages
.github/workflows/ci.yml Lint, type check, tests, and Docker build
```

## Limitations and responsible use

- **Single-center evaluation:** no external-site or external-population validation is reported.
- **Device dependence:** test MRE ranges from 0.425 to 1.873 mm across device groups; several groups contain fewer than 15 images.
- **Annotation noise:** seven test landmark pairs are marked contested by the project's >10 mm disagreement rule; official and clean metrics are both reported.
- **Calibration:** wrong pixel size produces wrong millimetre distances; the service can warn about some implausible inputs but cannot verify calibration.
- **Tracing semantics:** reference lines and profile polylines are straight connections among landmarks, not segmented anatomical boundaries.
- **Medical status:** this is an experimental research tool, not a medical device or a substitute for clinician judgment.
