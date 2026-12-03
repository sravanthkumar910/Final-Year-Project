# ─────────────────────────────────────────────────────────────────────────────
# NEXUS AI Multimodal Intelligence Platform — Production Full-Stack Dockerfile
# Builds React + Vite frontend and serves it together with FastAPI + PyTorch
# Compatible with Render, Hugging Face Spaces, Railway, Fly.io, and Docker
# ─────────────────────────────────────────────────────────────────────────────

FROM node:20-slim AS frontend-build
WORKDIR /frontend
COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/frontend/package.json \
     nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/frontend ./
RUN npm run build

FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 tesseract-ocr libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/backend/requirements.txt ./backend/requirements.txt
COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/docker/torch-constraints.txt ./docker/torch-constraints.txt

RUN pip install --no-cache-dir \
    --index-url https://download.pytorch.org/whl/cpu \
    --extra-index-url https://pypi.org/simple \
    torch==2.5.1+cpu torchvision==0.20.1+cpu torchaudio==2.5.1+cpu \
    && pip install --no-cache-dir -c docker/torch-constraints.txt -r backend/requirements.txt

ENV PYTHONPATH=/app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PORT=8000
ENV CORS_ORIGINS=*
ENV DATABASE_URL=sqlite:////app/data/nexus.db
ENV REPORTS_DIR=/app/reports
ENV UPLOADS_DIR=/app/data/raw
ENV MODEL_CACHE_DIR=/app/models/checkpoints
ENV FRONTEND_DIST_DIR=/app/frontend/dist
ENV HF_HOME=/app/.cache/huggingface

COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/backend ./backend
COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/ml ./ml
COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/preprocessing ./preprocessing
COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/training ./training
COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/datasets ./datasets
COPY nexus-ai-multimodal-developer/nexus-ai-multimodal-developer/sample_inputs ./sample_inputs
COPY --from=frontend-build /frontend/dist ./frontend/dist

# Pre-cache Whisper-tiny into shared HF_HOME during image build so first cloud request does not time out
RUN mkdir -p /app/.cache/huggingface \
    && python -c "from transformers import pipeline; pipeline('automatic-speech-recognition', model='openai/whisper-tiny')" || true

RUN groupadd --system nexus \
    && useradd --system --gid nexus --home-dir /home/nexus --create-home nexus \
    && mkdir -p /app/data/raw /app/reports /app/models/checkpoints /app/datasets/raw /app/.cache/huggingface \
    && chown -R nexus:nexus /app /home/nexus

USER nexus
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; p=os.getenv('PORT','8000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/api/v1/health', timeout=5)"

CMD ["sh", "-c", "uvicorn backend.app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
