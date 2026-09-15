"""
RAG Pipeline — SQLite Database Layer

Tracks projects, documents, images, and ingestion job status.
All IDs are UUIDs generated at creation time.
"""
import sqlite3
import json
from pathlib import Path
from datetime import datetime, timezone
from contextlib import contextmanager

from backend.config import DB_PATH


# ── Schema ─────────────────────────────────────────────
SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id              TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    description     TEXT DEFAULT '',
    settings        TEXT DEFAULT '{}',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id              TEXT PRIMARY KEY,
    project_id      TEXT NOT NULL,
    filename        TEXT NOT NULL,
    file_hash       TEXT NOT NULL,
    file_size_bytes INTEGER DEFAULT 0,
    page_count      INTEGER DEFAULT 0,
    status          TEXT DEFAULT 'uploaded',
    markdown_path   TEXT DEFAULT '',
    assets_dir      TEXT DEFAULT '',
    original_path   TEXT DEFAULT '',
    error_message   TEXT DEFAULT '',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS images (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL,
    filename        TEXT NOT NULL,
    local_path      TEXT NOT NULL,
    page_number     INTEGER DEFAULT 0,
    width           INTEGER DEFAULT 0,
    height          INTEGER DEFAULT 0,
    created_at      TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chunks (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL,
    chunk_index     INTEGER DEFAULT 0,
    type            TEXT DEFAULT 'text',
    content         TEXT NOT NULL,
    page_number     INTEGER DEFAULT 0,
    parent_header   TEXT DEFAULT '',
    embedding_model TEXT DEFAULT '',
    metadata        TEXT DEFAULT '{}',
    created_at      TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id              TEXT PRIMARY KEY,
    document_id     TEXT NOT NULL UNIQUE,
    status          TEXT DEFAULT 'queued',
    progress        INTEGER DEFAULT 0,
    stage           TEXT DEFAULT '',
    error_message   TEXT DEFAULT '',
    started_at      TEXT DEFAULT '',
    completed_at    TEXT DEFAULT '',
    created_at      TEXT NOT NULL,
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
);
"""


def _now() -> str:
    """UTC ISO timestamp."""
    return datetime.now(timezone.utc).isoformat()


def init_db():
    """Create tables if they don't exist."""
    with get_db() as db:
        db.executescript(SCHEMA_SQL)


@contextmanager
def get_db():
    """Yield a SQLite connection with row_factory=Row, auto-commit on success."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── Project Queries ────────────────────────────────────

def create_project(project_id: str, name: str, description: str = "") -> dict:
    now = _now()
    with get_db() as db:
        db.execute(
            "INSERT INTO projects (id, name, description, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
            (project_id, name, description, now, now),
        )
    return get_project(project_id)


def get_project(project_id: str) -> dict | None:
    with get_db() as db:
        row = db.execute("SELECT * FROM projects WHERE id = ?", (project_id,)).fetchone()
    return dict(row) if row else None


def list_projects() -> list[dict]:
    with get_db() as db:
        rows = db.execute("SELECT * FROM projects ORDER BY created_at DESC").fetchall()
    return [dict(r) for r in rows]


def update_project(project_id: str, **kwargs) -> dict | None:
    allowed = {"name", "description", "settings"}
    fields = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
    if not fields:
        return get_project(project_id)
    fields["updated_at"] = _now()
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values()) + [project_id]
    with get_db() as db:
        db.execute(f"UPDATE projects SET {set_clause} WHERE id = ?", values)
    return get_project(project_id)


def delete_project(project_id: str) -> bool:
    with get_db() as db:
        cursor = db.execute("DELETE FROM projects WHERE id = ?", (project_id,))
    return cursor.rowcount > 0


# ── Document Queries ───────────────────────────────────

def create_document(doc_id: str, project_id: str, filename: str,
                    file_hash: str, file_size_bytes: int,
                    original_path: str, assets_dir: str) -> dict:
    now = _now()
    with get_db() as db:
        db.execute(
            """INSERT INTO documents
               (id, project_id, filename, file_hash, file_size_bytes,
                original_path, assets_dir, status, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, 'uploaded', ?, ?)""",
            (doc_id, project_id, filename, file_hash, file_size_bytes,
             original_path, assets_dir, now, now),
        )
    return get_document(doc_id)


def get_document(doc_id: str) -> dict | None:
    with get_db() as db:
        row = db.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(row) if row else None


def list_documents(project_id: str) -> list[dict]:
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM documents WHERE project_id = ? ORDER BY created_at DESC",
            (project_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def update_document(doc_id: str, **kwargs) -> dict | None:
    allowed = {"status", "markdown_path", "page_count", "error_message"}
    fields = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
    if not fields:
        return get_document(doc_id)
    fields["updated_at"] = _now()
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values()) + [doc_id]
    with get_db() as db:
        db.execute(f"UPDATE documents SET {set_clause} WHERE id = ?", values)
    return get_document(doc_id)


def delete_document(doc_id: str) -> bool:
    with get_db() as db:
        cursor = db.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    return cursor.rowcount > 0


def check_duplicate_hash(project_id: str, file_hash: str) -> dict | None:
    """Check if a document with the same hash already exists in this project."""
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM documents WHERE project_id = ? AND file_hash = ?",
            (project_id, file_hash),
        ).fetchone()
    return dict(row) if row else None


# ── Image Queries ──────────────────────────────────────

def create_image(image_id: str, document_id: str, filename: str,
                 local_path: str, page_number: int = 0,
                 width: int = 0, height: int = 0) -> dict:
    now = _now()
    with get_db() as db:
        db.execute(
            """INSERT INTO images
               (id, document_id, filename, local_path, page_number, width, height, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (image_id, document_id, filename, local_path, page_number, width, height, now),
        )
    return {"id": image_id, "document_id": document_id, "filename": filename,
            "local_path": local_path, "page_number": page_number}


def list_images(document_id: str) -> list[dict]:
    with get_db() as db:
        rows = db.execute(
            "SELECT * FROM images WHERE document_id = ? ORDER BY page_number",
            (document_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# ── Chunk Queries ──────────────────────────────────────

def create_chunk(chunk_id: str, document_id: str, chunk_index: int,
                 chunk_type: str, content: str, page_number: int = 0,
                 parent_header: str = "", embedding_model: str = "",
                 metadata: dict = None) -> dict:
    import json
    now = _now()
    meta_str = json.dumps(metadata or {})
    with get_db() as db:
        db.execute(
            """INSERT INTO chunks
               (id, document_id, chunk_index, type, content, page_number,
                parent_header, embedding_model, metadata, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (chunk_id, document_id, chunk_index, chunk_type, content,
             page_number, parent_header, embedding_model, meta_str, now),
        )
    return {
        "id": chunk_id, "document_id": document_id, "chunk_index": chunk_index,
        "type": chunk_type, "content": content, "page_number": page_number,
        "parent_header": parent_header, "embedding_model": embedding_model,
        "metadata": meta_str, "created_at": now,
    }


def list_chunks(document_id: str, chunk_type: str = None) -> list[dict]:
    with get_db() as db:
        if chunk_type:
            rows = db.execute(
                "SELECT * FROM chunks WHERE document_id = ? AND type = ? ORDER BY chunk_index",
                (document_id, chunk_type),
            ).fetchall()
        else:
            rows = db.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index",
                (document_id,),
            ).fetchall()
    return [dict(r) for r in rows]


def get_chunks_by_document(document_id: str) -> list[dict]:
    return list_chunks(document_id)


def delete_chunks_by_document(document_id: str) -> int:
    with get_db() as db:
        cursor = db.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
    return cursor.rowcount


# ── Ingestion Job Queries ──────────────────────────────

def create_ingestion_job(job_id: str, document_id: str) -> dict:
    now = _now()
    with get_db() as db:
        db.execute(
            """INSERT INTO ingestion_jobs
               (id, document_id, status, progress, stage, created_at)
               VALUES (?, ?, 'queued', 0, 'waiting', ?)""",
            (job_id, document_id, now),
        )
    return get_ingestion_job(job_id)


def get_ingestion_job(job_id: str) -> dict | None:
    with get_db() as db:
        row = db.execute("SELECT * FROM ingestion_jobs WHERE id = ?", (job_id,)).fetchone()
    return dict(row) if row else None


def get_ingestion_job_by_document(document_id: str) -> dict | None:
    with get_db() as db:
        row = db.execute(
            "SELECT * FROM ingestion_jobs WHERE document_id = ?", (document_id,)
        ).fetchone()
    return dict(row) if row else None


def update_ingestion_job(job_id: str, **kwargs) -> dict | None:
    allowed = {"status", "progress", "stage", "error_message", "started_at", "completed_at"}
    fields = {k: v for k, v in kwargs.items() if k in allowed and v is not None}
    if not fields:
        return get_ingestion_job(job_id)
    set_clause = ", ".join(f"{k} = ?" for k in fields)
    values = list(fields.values()) + [job_id]
    with get_db() as db:
        db.execute(f"UPDATE ingestion_jobs SET {set_clause} WHERE id = ?", values)
    return get_ingestion_job(job_id)
