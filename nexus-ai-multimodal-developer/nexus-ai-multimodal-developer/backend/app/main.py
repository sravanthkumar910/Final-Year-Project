import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.app.core.config import CORS_ORIGINS, FRONTEND_DIST_DIR
from backend.app.database.db import init_db
from backend.app.api.routes import router, control_router

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="NEXUS AI Multimodal Intelligence Platform",
    description="Professional multimodal analysis platform for audio, image, text, video, and document signals with reliability-aware fusion, explainable inference, and report generation.",
    version="1.0.0",
    lifespan=lifespan,
)

allow_all_origins = "*" in CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[] if allow_all_origins else CORS_ORIGINS,
    allow_origin_regex=".*" if allow_all_origins else None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(control_router)

_SPA_INDEX = FRONTEND_DIST_DIR / "index.html"
if _SPA_INDEX.is_file():
    _ASSETS_DIR = FRONTEND_DIST_DIR / "assets"
    if _ASSETS_DIR.is_dir():
        app.mount("/assets", StaticFiles(directory=str(_ASSETS_DIR)), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    def serve_spa_root():
        return FileResponse(_SPA_INDEX)

    @app.get("/{full_path:path}", include_in_schema=False)
    def serve_spa_fallback(full_path: str):
        if full_path.startswith(("api/", "api", "docs", "redoc", "openapi.json")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = (FRONTEND_DIST_DIR / full_path).resolve()
        dist_root = FRONTEND_DIST_DIR.resolve()
        if candidate.is_file() and candidate.is_relative_to(dist_root):
            return FileResponse(candidate)
        return FileResponse(_SPA_INDEX)
else:
    @app.get("/")
    def root():
        return {"message": "NEXUS AI Multimodal Intelligence Platform", "docs": "/docs"}
