# NEXUS AI – Final Year Project

This project presents a professional multimodal AI research system designed as a final-year academic project. It accepts **audio, image, text, and video** inputs, processes them through modality-specific encoders, and combines them using a **reliability-aware adaptive fusion** mechanism, **cross-modal attention**, and a **multimodal transformer** pipeline.

The platform includes a FastAPI backend, a modern React + TypeScript dashboard, SQLite database storage, report generation, and an explainable decision-support interface suitable for research presentation, evaluation, and demo purposes.

> This project is intentionally presented as a research and engineering prototype: the architecture is real and end-to-end functional, while the model weights remain untrained until you supply a proper labeled dataset and run training.

## Project objective

The goal of this work is to build a multimodal intelligence platform that can reason across heterogeneous input sources and estimate the reliability of each modality before final decision-making. The system is designed to support academic evaluation, demo validation, and extension into applied AI projects.

## Final-year project positioning

- Research focus: multimodal fusion and reliability estimation
- Application domain: explainable AI decision support
- System design: modular backend, frontend dashboard, and ML pipeline
- Presentation value: suitable for final-year project defense, documentation, and demo

---

## 1. Architecture

```
USER INPUT (image / text / audio / video)
        │
        ▼
MODALITY-SPECIFIC PREPROCESSING  (preprocessing/*.py)
        │
        ▼
FEATURE EXTRACTION               (ml/encoders/*.py)
   Image: ViT-B/16 (HF/torchvision) — fallback: lightweight CNN
   Text:  BERT (HF transformers)    — fallback: BiLSTM
   Audio: Whisper transcription + librosa MFCC acoustic embedding
   Video: OpenCV frame sampling → per-frame image encoder → temporal Transformer
        │
        ▼
FEATURE PROJECTION               (ml/projection/projection_layers.py)
   → common 512-dim embedding space per modality
        │
        ▼
QUALITY ASSESSMENT               (preprocessing/quality_processor.py)
        │
        ▼
MODALITY RELIABILITY ESTIMATOR   (ml/reliability/reliability_estimator.py)
        │
        ▼
ADAPTIVE FUSION                  (ml/fusion/adaptive_fusion.py)
        │
        ▼
CROSS-MODAL ATTENTION            (ml/attention/cross_modal_attention.py)
        │
        ▼
MULTIMODAL TRANSFORMER           (ml/transformer/multimodal_transformer.py)
        │
        ▼
PREDICTION HEAD                  (ml/heads/prediction_head.py)
        │
        ▼
RESULT + RELIABILITY + FUSION WEIGHTS → DATABASE → DASHBOARD → PDF REPORT
```

All of the above is wired together in **`ml/pipeline.py`** (`NexusAIModel` /
`run_multimodal_analysis`).

### Pretrained vs. proposed/trainable components

| Pretrained / frozen by default | Proposed & trainable (NEXUS AI contribution) |
|---|---|
| ViT-B/16 (image) | Feature projection layers |
| BERT (text) | Modality reliability estimator |
| Whisper (audio transcription) | Adaptive fusion |
| — | Cross-modal attention |
| — | Multimodal Transformer |
| — | Prediction head |

Set `FREEZE_ENCODERS=false` in `.env` to fine-tune the pretrained encoders'
final layers after the rest of the pipeline is trained.

---

## 2. Honest status of this project

This was built and tested inside a sandboxed dev environment **with no
internet access to huggingface.co / download.pytorch.org**. That has two
consequences you should know about:

1. **The image/text encoders currently run on their fallback paths**
   (a small real CNN and a real BiLSTM, respectively — genuine forward
   passes, not fakes) instead of ViT-B/16 / BERT, because those weights
   could not be downloaded here. **On your machine, with internet access,
   they will automatically use the real pretrained models** — no code
   change needed, it's a runtime `try/except` in `ml/encoders/*.py`. You'll
   see which backend is active in every API response
   (`encoder_backends`) and in `/api/v1/model/info`.
2. **All proposed NEXUS components (projection, reliability estimator,
   adaptive fusion, cross-modal attention, transformer, prediction head)
   are genuinely trainable and verified to receive gradients** (see
   `tests/ml/test_pipeline.py::test_model_forward_gradients_flow_to_trainable_parts`),
   but their weights are **randomly initialized** until you run
   `training/train.py` on a real labeled dataset. That means predictions
   returned right now are architecturally real (a full forward pass through
   every module described above) but not yet *meaningful* — treat
   confidence scores as untrained-model output until you train on data.

Every API response includes a `model_note` field stating this plainly, and
the PDF report reproduces it, so nobody downstream mistakes an untrained
demo run for a validated result.

The Training page supports both a synthetic smoke test and actual supervised
training on labeled CSV/JSON/JSONL files. Labeled files must contain `label`
values `credible` or `needs_review`, and have at least ten examples per class.
Each row also needs at least one non-empty `text`, `image`, `audio`, or `video`
column. Media paths are relative to the dataset file and are restricted to
`datasets/raw`. For multimodal datasets, upload a ZIP containing the labeled
file and its referenced assets in the same relative folder structure; the
workspace extracts it safely and lists the staged labeled files for training.

Real training uses a deterministic stratified held-out validation split,
reports accuracy, macro-F1, per-class precision/recall, and a confusion matrix
for that split, saves the best checkpoint to
`models/checkpoints/nexus-multimodal.pt`, and reloads it into live inference.
These metrics measure only that dataset split; independent, representative
test data is still needed for a defensible research claim. Synthetic smoke
runs do not save or replace the inference checkpoint. Training and inference
use the same modality encoder instances; the checkpoint includes their weights,
so feature extraction remains consistent after a restart. Before labeled
training, inference explicitly identifies its randomly initialized weights as
untrained.

The workspace reports measured preprocessing features, model confidence,
modality reliability, and fusion weights. Accuracy and ground-truth matches
remain unevaluated for inference results; training metrics are only shown for
the held-out labeled dataset split.

---

## 3. Project structure

```
nexus-ai-multimodal-developer/
├── backend/            FastAPI app (API, DB, PDF report service)
│   └── app/{api,core,database,models,services}/
├── ml/                 All NEXUS AI model code (encoders + proposed components)
│   └── {encoders,projection,reliability,fusion,attention,transformer,heads}/
├── preprocessing/       image/text/audio/video/quality processors
├── training/            train.py, config.py
├── experiments/baseline/  baseline fusion comparison (Section 21)
├── datasets/             loader/schema interfaces for plugging in real data
├── frontend/            React + TypeScript + Tailwind dashboard
├── tests/{ml,backend}/  pytest coverage for model, API, data, and experiment workflows
├── docker/               Dockerfile.backend, Dockerfile.frontend
├── docker-compose.yml
├── .env.example
└── data/, reports/, models/checkpoints/
```

---

## 4. Installation

### Backend
```bash
cd nexus-ai-multimodal-developer
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
cp .env.example .env
```

System dependencies for full functionality (optional but recommended):
- `tesseract-ocr` (image OCR) — `apt install tesseract-ocr` / `brew install tesseract`
- `ffmpeg` (video decoding) — `apt install ffmpeg` / `brew install ffmpeg`

### Frontend
```bash
cd frontend
npm install
```

---

## 5. Running

**Backend:**
```bash
# macOS/Linux
PYTHONPATH=. uvicorn backend.app.main:app --reload --port 8000

# Windows PowerShell
$env:PYTHONPATH = "."; uvicorn backend.app.main:app --reload --port 8000

# Windows PowerShell shortcut from the repository root
.\start-backend.ps1
```
Swagger docs: http://localhost:8000/docs

**Frontend:**
```bash
cd frontend
npm run dev
```
Dashboard: http://localhost:5173 (proxies `/api` to the backend)

Windows PowerShell shortcut from the repository root:
```powershell
.\start-frontend.ps1
```

To proxy the frontend to a backend on a non-default port, set
`VITE_API_PROXY_TARGET` before starting Vite (for example,
`http://127.0.0.1:8001`).

### Container deployment (single host)

Docker Compose runs the production frontend and API on one host. The API is
private to the Compose network; only the frontend is published, and the
default host binding is loopback-only.

From the project root in PowerShell:

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Generate a unique secret and paste it into the `SECRET_KEY` entry in `.env`:

```powershell
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

Then validate and start the services:

```powershell
docker compose config --quiet
docker compose up --build -d
docker compose ps
```

Open the dashboard at `http://127.0.0.1:8080`; API documentation is available
at `http://127.0.0.1:8080/api/docs`. Set `APP_PORT` to change the host port.
For a host-level HTTPS reverse proxy, keep `APP_BIND_ADDRESS=127.0.0.1` and
proxy to that local port. Only set `APP_BIND_ADDRESS=0.0.0.0` when the host
firewall and an external TLS/authentication proxy are configured.

Persistent Docker volumes store the SQLite database, reports, model
checkpoints, uploads, and datasets. `docker compose down` stops the services
without deleting these volumes. The SQLite configuration is intended for a
single application instance, not horizontal scaling.

**Deployment limitations:** this is a B.Tech research prototype, not a
secured multi-user production service. Authentication is not implemented,
and model outputs are not validated until trained and evaluated with
representative labeled data. Do not expose it directly to the public internet;
use an HTTPS reverse proxy with access control, and review upload limits,
backups, and data retention for your deployment.

Before publishing, run:

```powershell
python -m pytest tests -q
Set-Location frontend; npm run build; Set-Location ..
docker compose config --quiet
```

---

## 6. Downloadable analysis reports (the document-export feature)

Every call to `POST /api/v1/multimodal/analyze` accepts
`generate_report=true` (default). This generates a real PDF via
`backend/app/services/report_service.py` (using `reportlab`), saved to
`reports/<analysis_id>.pdf`, containing:

- Prediction + confidence + per-class probabilities
- Per-modality reliability scores (bar chart)
- Adaptive fusion weights (bar chart)
- OCR text / transcription / modality metadata
- One unified input/output table (unprovided modalities and unrecognized event labels appear as `null`) and a grounded combined-output paragraph
- Audio waveform-envelope and video frame-change timeline charts, with the supplied text, OCR, and transcription shown as available
- Available vs. missing modalities, processing time, device, timestamp

Download it via `GET /api/v1/results/{id}/report`, or click **"Download
Report (PDF)"** on the dashboard's Results panel or History list — every
past analysis keeps its report downloadable.

The workspace also previews selected images and videos, displays audio playback
with a waveform derived from the decoded audio signal, and shows result-side
waveform and video frame-change profiles with the combined evidence paragraph.
Frame-change scores indicate visual differences between sampled frames; they do
not identify a specific action. The current classifier is not a cricket
event-recognition model, so batsman/action, run-count, and cheering labels stay
`null` unless explicitly stated in supplied text, image OCR, or audio
transcription.

---

## 7. API reference (selected)

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/v1/multimodal/analyze` | Full pipeline (any subset of image/text/audio/video) |
| POST | `/api/v1/analyze/image` \| `/text` \| `/audio` \| `/video` | Single-modality preprocessing only |
| GET | `/api/v1/results/{id}` | Fetch one stored result |
| GET | `/api/v1/results/{id}/report` | Download that result's PDF report |
| GET | `/api/v1/history?limit=50` | Recent analyses |
| DELETE | `/api/v1/history/{id}` | Delete a stored result |
| GET | `/api/v1/model/info` | Architecture, param count, active encoder backends |
| GET | `/api/v1/health` | Liveness + device (cpu/cuda) |

Specification-compatible control-plane routes are also available under `/api`:

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/upload/{audio\|image\|video}` | Validate and store an upload |
| POST | `/api/analyze/text`; `/api/analyze/multimodal` | Preprocess text or run inference |
| GET | `/api/models`; `/api/performance` | Model inventory and aggregate inference metrics |
| GET | `/api/datasets` | Dataset folder inventory and supported types |
| POST | `/api/datasets/upload` | Store CSV, JSON, JSONL, or ZIP dataset files |
| POST | `/api/train` | Queue a bounded training run and return its run ID |
| GET | `/api/training/{id}`; `/api/experiments` | Track training and experiment records |
| POST | `/api/experiments` | Save a researcher-authored experiment record |
| DELETE | `/api/experiments/{id}` | Delete an experiment record |

Full interactive docs (with example requests/responses) at `/docs`.

---

## 8. Training

```bash
PYTHONPATH=. python training/train.py --epochs 20 --batch-size 16
```

By default this trains on **synthetic random data** purely to prove the
full stack (reliability estimator → adaptive fusion → cross-attention →
transformer → head) is genuinely trainable end-to-end — you'll see loss
computed and gradients applied every step (verified: see
`tests/ml/test_pipeline.py`). Loss will not trend down on synthetic random
labels, by design — there is no real signal to learn.

**To train on real data:** implement a `torch.utils.data.Dataset` under
`datasets/loaders/` that yields the same dict shape used in
`ml/pipeline.NexusAIModel.forward` (`{"image": embedding_tensor, ...}` +
quality tensors + integer label), and swap `synthetic_batch()` in
`training/train.py` for your DataLoader. `training/config.py` reads all
hyperparameters from `.env` (`LEARNING_RATE`, `BATCH_SIZE`, `EPOCHS`,
`COMMON_EMBEDDING_DIM`, `DROPOUT`, `WEIGHT_DECAY`, `FREEZE_ENCODERS`).

---

## 9. Baselines (research comparison, Section 21)

```bash
PYTHONPATH=. python experiments/baseline/run_baselines.py
```

Runs the same projected multimodal batch through: single-modality,
concatenation, equal-weight fusion, standard attention fusion, and the
proposed reliability-aware Adaptive Fusion — reporting parameter counts and
(once trained) is where you'd log accuracy/F1 comparisons for your paper.

---

## 10. Missing-modality & robustness handling

The pipeline never fabricates a missing modality: `run_multimodal_analysis`
only encodes/projects/fuses modalities that were actually provided, softmax
fusion weights normalize over exactly the available set, and every result
reports `available_modalities` / `missing_modalities` explicitly. Test
coverage: `tests/ml/test_pipeline.py::test_missing_modality_no_crash`,
`::test_multimodal_analysis_text_only`.

---

## 11. Testing

```bash
PYTHONPATH=. pytest tests/ -v
```
14 tests covering: encoder shapes, missing-modality handling, gradient flow
through every proposed trainable module, full API round-trips (including
PDF report generation/download), and history CRUD.

---

## 12. Swapping to MongoDB / PostgreSQL

The app defaults to SQLite (zero-config). To use PostgreSQL, just set:
```
DATABASE_URL=postgresql://user:password@host:5432/nexus
```
No code changes needed — SQLAlchemy handles both identically. A
`docker-compose.yml` Postgres service is stubbed (commented) for reference.
For MongoDB (recommended if you want fully flexible per-modality metadata
documents instead of a fixed schema), replace `backend/app/database/db.py`
with a `pymongo`/`motor` client — the `AnalysisResult` fields map directly
to a MongoDB document shape already (everything is JSON-serializable).

---

## 13. Limitations & future work

- Encoders run on fallback (untrained) backends without internet access to
  Hugging Face/torchvision — see [Honest status](#2-honest-status-of-this-project).
- No real labeled dataset is bundled; `datasets/loaders/` defines the
  interface, bring your own data.
- Ablation study runner, YOLO object detection, and CSV/JSON experiment
  export are not yet implemented (architecture supports adding them: hook
  YOLO into `preprocessing/image_processor.py`'s `detected_objects` field;
  ablations are variations on which `ml/pipeline.py` modules are called).
- The frontend includes Workspace, Overview, Methodology, Landing, Login,
        Performance, Training, Dataset, Experiment, and Settings routes. Authentication
        is currently a local UI flow; connect it to an identity provider before exposing
        the application publicly.
- Training runs use the existing synthetic smoke-training path until a labeled
        dataset loader is configured. They must not be presented as validated accuracy.
