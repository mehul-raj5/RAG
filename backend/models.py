"""
RAG Pipeline — Pydantic Models (Request / Response schemas)
"""
from pydantic import BaseModel, Field
from typing import Optional


# ── Projects ───────────────────────────────────────────

class ProjectCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str = ""


class ProjectUpdate(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None


class ProjectResponse(BaseModel):
    id: str
    name: str
    description: str
    settings: str
    created_at: str
    updated_at: str
    document_count: int = 0


class ProjectListResponse(BaseModel):
    projects: list[ProjectResponse]


# ── Documents ──────────────────────────────────────────

class DocumentResponse(BaseModel):
    id: str
    project_id: str
    filename: str
    file_hash: str
    file_size_bytes: int
    page_count: int
    status: str
    markdown_path: str
    assets_dir: str
    original_path: str
    error_message: str
    created_at: str
    updated_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentResponse]


class DocumentUploadResponse(BaseModel):
    document: DocumentResponse
    job: "IngestionJobResponse"
    message: str


# ── Ingestion Jobs ─────────────────────────────────────

class IngestionJobResponse(BaseModel):
    id: str
    document_id: str
    status: str
    progress: int
    stage: str
    error_message: str
    started_at: str
    completed_at: str
    created_at: str


# ── Images ─────────────────────────────────────────────

class ImageResponse(BaseModel):
    id: str
    document_id: str
    filename: str
    local_path: str
    page_number: int
    width: int
    height: int
    created_at: str


class ImageListResponse(BaseModel):
    images: list[ImageResponse]


# ── Chunks ─────────────────────────────────────────────

class ChunkResponse(BaseModel):
    id: str
    document_id: str
    chunk_index: int
    type: str
    content: str
    page_number: int
    parent_header: str
    embedding_model: str
    metadata: str
    created_at: str


class ChunkListResponse(BaseModel):
    chunks: list[ChunkResponse]
    total: int


# ── Document Detail (with images + chunks) ─────────────

class DocumentDetailResponse(BaseModel):
    document: DocumentResponse
    images: list[ImageResponse]
    job: Optional[IngestionJobResponse] = None
    markdown_content: Optional[str] = None
