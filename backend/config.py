"""
RAG Pipeline — Configuration
"""
import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────
# Root of the project (one level above backend/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# All persistent data lives here
DATA_DIR = PROJECT_ROOT / "data"
PROJECTS_DIR = DATA_DIR / "projects"

# SQLite database
DB_PATH = DATA_DIR / "rag_pipeline.db"

# ── Defaults ───────────────────────────────────────────
DEFAULT_IMAGE_SCALE = 2.0          # Docling image extraction scale
MAX_UPLOAD_SIZE_MB = 100           # Max file upload in MB
ALLOWED_EXTENSIONS = {".pdf"}      # Supported file types for now

# ── Server ─────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
CORS_ORIGINS = ["*"]               # Allow frontend on any port

# ── Ensure directories exist ───────────────────────────
DATA_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
