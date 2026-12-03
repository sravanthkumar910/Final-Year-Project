import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.core.config import CORS_ORIGINS
from backend.app.database.db import init_db
from backend.app.api.routes import router, control_router

logging.basicConfig(level=logging.INFO)

@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    yield


app = FastAPI(
    title="NEXUS AI Multimodal Intelligence Platform",
    description="Professional multimodal analysis platform for audio, image, text, and video signals with reliability-aware fusion, explainable inference, and report generation.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router)
app.include_router(control_router)


@app.get("/")
def root():
    return {"message": "NEXUS AI Multimodal Intelligence Platform", "docs": "/docs"}
