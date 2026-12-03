# NEXUS AI Multimodal Intelligence Platform — Final Year Project

A Reliability-Aware Adaptive Fusion Framework for **Image, Text, Audio, Video, and Document/Dataset** understanding using cross-modal attention, multimodal transformers, explainable quality auditing, interactive Q&A, and automated PDF/TXT/JSON reporting.

> **Live Project Root:** `nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/`

---

## Deploying to Production (Cloud & Docker)

Root-level deployment configurations are included at the repository root (`Dockerfile`, `docker-compose.yml`, `render.yaml`, `railway.toml`, `.dockerignore`) so you can deploy directly from GitHub (`https://github.com/sravanthkumar910/Final-Year-Project`).

The production `Dockerfile` builds the **React + Vite frontend** and serves it together with the **FastAPI + PyTorch backend** on a single port (`$PORT`, defaulting to `8000`) with built-in `sample_inputs/` scenarios.

### Option 1: Hugging Face Spaces (Recommended Free Tier — 16 GB RAM)
PyTorch + librosa + transformers run comfortably in Hugging Face Spaces' free 16 GB RAM CPU container:
1. Create a new Space on [huggingface.co/spaces](https://huggingface.co/spaces) and choose **Docker** (Blank template).
2. Connect/push this repository, or upload the repo files.
3. Add a Space variable `PORT=7860` (or set `app_port: 8000` in your Space's `README.md` YAML header).
4. Optional: add `NEXUS_GEMINI_API_KEY` in Space **Secrets** to enable Gemini-powered narrative synthesis & Q&A.

### Option 2: Render.com (1-Click Blueprint via `render.yaml`)
1. Go to [dashboard.render.com](https://dashboard.render.com) → **New +** → **Blueprint**.
2. Connect `sravanthkumar910/Final-Year-Project`.
3. Render automatically reads `render.yaml`, builds `./Dockerfile`, sets `SECRET_KEY`, and monitors `/api/v1/health`.
4. *(Note: PyTorch + FastAPI requires at least Render Starter / Standard RAM; Render's 512 MB free tier may run out of memory during inference.)*

### Option 3: Railway (`railway.toml`)
1. Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo** (`Final-Year-Project`).
2. Railway automatically uses `railway.toml` + `./Dockerfile` and exposes the live public URL.

### Option 4: Local / VPS Docker Compose
From the `Final-Year-Project/` repository root:
```bash
docker compose up --build -d
```
Open `http://127.0.0.1:8080` (or `http://127.0.0.1:8080/docs` for Swagger API docs).

### Option 5: Split Frontend (Vercel) + Backend (Render / Railway)
- **Backend:** Deploy using `./Dockerfile` (or `nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/docker/Dockerfile.backend`), with `CORS_ORIGINS=https://your-vercel-app.vercel.app`.
- **Frontend:** Set Vercel Root Directory to `nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/frontend`, Build Command `npm run build`, Output Directory `dist`, and Environment Variable `VITE_API_BASE_URL=https://your-backend-url.onrender.com`.

---

## Running Locally on Windows (PowerShell)

From `Final-Year-Project\nexus-ai-multimodal-developer\`:
```powershell
# Terminal 1 — Backend (http://127.0.0.1:8001)
.\start-backend.ps1

# Terminal 2 — Frontend (http://127.0.0.1:5173)
.\start-frontend.ps1
```
Then open `http://127.0.0.1:5173` and click **⚡ Load Sample Pack** to test all 5 modalities in one click!
