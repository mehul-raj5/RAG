"""
RAG Pipeline — FastAPI Application Entry Point

Serves the API for project/document management and document ingestion.
Frontend is served separately (e.g., via python -m http.server on port 8080).
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.config import CORS_ORIGINS, DATA_DIR
from backend.database import init_db
from backend.routers.projects import router as projects_router
from backend.routers.documents import router as documents_router, ingestion_router
from backend.routers.chat import router as chat_router

# ── Logging ────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(levelname)-7s │ %(name)s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── App Lifespan ───────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database on startup."""
    logger.info("Initializing database...")
    init_db()
    logger.info("Database ready.")
    yield
    logger.info("Shutting down.")


# ── FastAPI App ────────────────────────────────────────
app = FastAPI(
    title="RAG Pipeline API",
    description="Document ingestion and parsing for RAG workflows",
    version="0.1.0",
    lifespan=lifespan,
)

# ── CORS ───────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ────────────────────────────────────────────
app.include_router(projects_router)
app.include_router(documents_router)
app.include_router(ingestion_router)
app.include_router(chat_router)

# ── Static files (serve extracted assets) ──────────────
app.mount("/data", StaticFiles(directory=str(DATA_DIR)), name="data")


# ── Health Check ───────────────────────────────────────
@app.get("/api/health")
def health_check():
    return {"status": "ok", "service": "rag-pipeline"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)
