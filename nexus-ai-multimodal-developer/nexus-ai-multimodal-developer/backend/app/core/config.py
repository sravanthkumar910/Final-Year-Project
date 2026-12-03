import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent.parent

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'nexus.db'}")
REPORTS_DIR = Path(os.getenv("REPORTS_DIR", BASE_DIR / "reports"))
UPLOADS_DIR = Path(os.getenv("UPLOADS_DIR", BASE_DIR / "data" / "raw"))
FRONTEND_DIST_DIR = Path(os.getenv("FRONTEND_DIST_DIR", BASE_DIR / "frontend" / "dist"))
CORS_ORIGINS = [
	origin.strip()
	for origin in os.getenv(
		"CORS_ORIGINS",
		"http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174,http://localhost:8080,http://127.0.0.1:8080,http://localhost:3000",
	).split(",")
	if origin.strip()
]
SECRET_KEY = os.getenv("SECRET_KEY", "dev-secret-change-me")

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
if DATABASE_URL.startswith("sqlite:///"):
	db_file = Path(DATABASE_URL.replace("sqlite:///", "", 1))
	if not db_file.is_absolute():
		db_file = BASE_DIR / db_file
	db_file.parent.mkdir(parents=True, exist_ok=True)
