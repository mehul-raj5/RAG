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

# ── Local .env (gitignored) ────────────────────────────
# Minimal loader: KEY=VALUE lines; real environment variables win.
_ENV_FILE = PROJECT_ROOT / ".env"
if _ENV_FILE.exists():
    for _line in _ENV_FILE.read_text().splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _key, _value = _line.split("=", 1)
            os.environ.setdefault(_key.strip(), _value.strip())

# ── Knowledge Graph (Neo4j) ────────────────────────────
# The graph is optional: if Neo4j is unreachable, RAG runs on vectors alone.
NEO4J_URI = os.environ.get("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.environ.get("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.environ.get("NEO4J_PASSWORD", "")
GRAPH_EXTRACTION_BATCH = 8         # Chunks per Gemini extraction call
GRAPH_MAX_HOPS = 2                 # Multi-hop traversal depth at query time
GRAPH_EXPANSION_LIMIT = 3          # Max extra chunks the graph adds per query
GRAPH_HUB_MENTION_LIMIT = 50       # Entities in more chunks than this are hubs: never seeds or hops

# ── Server ─────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
CORS_ORIGINS = ["*"]               # Allow frontend on any port

# ── Ensure directories exist ───────────────────────────
DATA_DIR.mkdir(parents=True, exist_ok=True)
PROJECTS_DIR.mkdir(parents=True, exist_ok=True)
