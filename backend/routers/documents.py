"""
RAG Pipeline — Document Endpoints

Upload, list, retrieve, and delete documents within projects.
Triggers background ingestion on upload.
"""
import hashlib
import logging
import shutil
import uuid
import threading
from pathlib import Path
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, UploadFile, File, Form, BackgroundTasks

from backend import database as db
from backend.config import PROJECTS_DIR, ALLOWED_EXTENSIONS, MAX_UPLOAD_SIZE_MB
from backend.models import (
    DocumentResponse,
    DocumentListResponse,
    DocumentUploadResponse,
    DocumentDetailResponse,
    IngestionJobResponse,
    ImageListResponse,
    ChunkResponse,
    ChunkListResponse,
)
from backend.services.parsing_service import parse_document

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/projects/{project_id}/documents", tags=["documents"])


@router.get("", response_model=DocumentListResponse)
def list_documents(project_id: str):
    """List all documents in a project."""
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    docs = db.list_documents(project_id)
    return DocumentListResponse(documents=[DocumentResponse(**d) for d in docs])


@router.post("", response_model=DocumentUploadResponse, status_code=201)
def upload_document(
    project_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    api_key: str | None = Form(None),
):
    """
    Upload a PDF document to a project.
    - Validates file type and size
    - Computes file hash (dedup check)
    - Saves original file
    - Queues background ingestion (Docling + PyMuPDF4LLM)
    """
    # Validate project exists
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Validate file extension
    filename = file.filename or "document.pdf"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {ALLOWED_EXTENSIONS}",
        )

    # Read file content
    content = file.file.read()
    file_size = len(content)

    # Validate size
    if file_size > MAX_UPLOAD_SIZE_MB * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail=f"File exceeds {MAX_UPLOAD_SIZE_MB}MB limit",
        )

    # Compute SHA-256 hash
    file_hash = hashlib.sha256(content).hexdigest()

    # Check for duplicate in this project
    existing = db.check_duplicate_hash(project_id, file_hash)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Duplicate file. Already uploaded as '{existing['filename']}' (ID: {existing['id']})",
        )

    # Generate IDs
    doc_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())

    # Create directory structure
    doc_dir = PROJECTS_DIR / project_id / doc_id
    original_dir = doc_dir / "original"
    assets_dir = doc_dir / "assets"
    markdown_dir = doc_dir / "markdown"

    original_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)
    markdown_dir.mkdir(parents=True, exist_ok=True)

    # Save original file
    original_path = original_dir / filename
    original_path.write_bytes(content)

    # Create DB records
    doc = db.create_document(
        doc_id=doc_id,
        project_id=project_id,
        filename=filename,
        file_hash=file_hash,
        file_size_bytes=file_size,
        original_path=str(original_path),
        assets_dir=str(assets_dir),
    )

    job = db.create_ingestion_job(job_id=job_id, document_id=doc_id)

    # Queue background ingestion (the Gemini key is passed in memory, never stored)
    background_tasks.add_task(_run_ingestion, doc_id, job_id, api_key)

    logger.info(f"Document uploaded: {filename} (ID: {doc_id}, Job: {job_id})")

    return DocumentUploadResponse(
        document=DocumentResponse(**doc),
        job=IngestionJobResponse(**job),
        message=f"Upload successful. Ingestion queued (Job: {job_id})",
    )


@router.get("/{document_id}", response_model=DocumentDetailResponse)
def get_document(project_id: str, document_id: str):
    """Get document details including images, job status, and optionally the markdown content."""
    doc = db.get_document(document_id)
    if not doc or doc["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Document not found")

    images = db.list_images(document_id)
    job = db.get_ingestion_job_by_document(document_id)

    # Read markdown content if available
    markdown_content = None
    if doc["markdown_path"]:
        md_path = Path(doc["markdown_path"])
        if md_path.exists():
            markdown_content = md_path.read_text(encoding="utf-8")

    return DocumentDetailResponse(
        document=DocumentResponse(**doc),
        images=images,
        job=IngestionJobResponse(**job) if job else None,
        markdown_content=markdown_content,
    )


@router.get("/{document_id}/images", response_model=ImageListResponse)
def list_document_images(project_id: str, document_id: str):
    """List all extracted images for a document."""
    doc = db.get_document(document_id)
    if not doc or doc["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Document not found")

    images = db.list_images(document_id)
    return ImageListResponse(images=images)


@router.get("/{document_id}/chunks", response_model=ChunkListResponse)
def list_document_chunks(project_id: str, document_id: str, type: str = None):
    """List all chunks for a document, optionally filtered by type (text/table/image)."""
    doc = db.get_document(document_id)
    if not doc or doc["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Document not found")

    chunks = db.list_chunks(document_id, chunk_type=type)
    return ChunkListResponse(
        chunks=[ChunkResponse(**c) for c in chunks],
        total=len(chunks),
    )


@router.delete("/{document_id}", status_code=204)
def delete_document(project_id: str, document_id: str):
    """Delete a document and all its associated data (files, chunks, vectors)."""
    doc = db.get_document(document_id)
    if not doc or doc["project_id"] != project_id:
        raise HTTPException(status_code=404, detail="Document not found")

    # Delete vectors from ChromaDB
    from backend.services.vector_store import delete_document_vectors
    delete_document_vectors(document_id)

    # Delete the document's knowledge-graph nodes and relations
    from backend.services.graph_service import delete_document_graph
    delete_document_graph(document_id)

    # Delete filesystem data
    doc_dir = PROJECTS_DIR / project_id / document_id
    if doc_dir.exists():
        shutil.rmtree(doc_dir)

    # Delete from DB (cascades to images, chunks, and jobs)
    db.delete_document(document_id)


# ── Ingestion Status ───────────────────────────────────

ingestion_router = APIRouter(prefix="/api/ingestion", tags=["ingestion"])


@ingestion_router.get("/{job_id}/status", response_model=IngestionJobResponse)
def get_ingestion_status(job_id: str):
    """Poll the status of an ingestion job."""
    job = db.get_ingestion_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Ingestion job not found")
    return IngestionJobResponse(**job)


# ── Background Ingestion ──────────────────────────────

def _run_ingestion(document_id: str, job_id: str, api_key: str | None = None):
    """
    Background task: run the full parsing pipeline.
    Updates job status and document record as it progresses.
    """
    now = datetime.now(timezone.utc).isoformat()

    try:
        # Mark as running
        db.update_ingestion_job(job_id, status="running", started_at=now, progress=5)
        db.update_document(document_id, status="processing")

        # Run the parsing pipeline
        result = parse_document(document_id, job_id, api_key=api_key)

        # Update document with results
        db.update_document(
            document_id,
            status="completed",
            markdown_path=result["markdown_path"],
            page_count=result["page_count"],
        )

        # Mark job complete
        completed_at = datetime.now(timezone.utc).isoformat()
        db.update_ingestion_job(
            job_id,
            status="completed",
            progress=100,
            stage="done",
            completed_at=completed_at,
        )

        logger.info(
            f"Ingestion complete: doc={document_id}, "
            f"pages={result['page_count']}, images={len(result['images'])}, "
            f"chunks={len(result.get('chunks', []))}"
        )

    except Exception as e:
        logger.exception(f"Ingestion failed for document {document_id}")
        db.update_ingestion_job(
            job_id,
            status="failed",
            stage="error",
            error_message=str(e),
        )
        db.update_document(
            document_id,
            status="failed",
            error_message=str(e),
        )
