"""
RAG Pipeline — Chat Endpoints

Provides the REST API for the chat interface.
Accepts user messages, runs the full RAG pipeline, and returns
AI-generated answers with citations.
"""
import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from backend import database as db
from backend.services.chat_service import chat as rag_chat

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/projects/{project_id}/chat", tags=["chat"])


# ── Request / Response Models ──────────────────────────

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    document_id: str | None = None
    top_k: int = 5
    include_images: bool = True
    history: list[ChatMessage] = []
    api_key: str | None = None


class CitationItem(BaseModel):
    ref: int
    type: str
    page: int
    parent_header: str
    content_preview: str
    relevance: int
    document_id: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[CitationItem]
    context_count: int
    model: str


# ── Endpoints ──────────────────────────────────────────

@router.post("", response_model=ChatResponse)
def send_chat_message(project_id: str, request: ChatRequest):
    """
    Send a message to the RAG pipeline.

    The pipeline:
      1. Dual-embeds the query (BGE text + CLIP text)
      2. Searches both vector collections with project_id pre-filter
      3. Sorts results by page number (context reconciliation)
      4. Builds a multi-modal prompt (text + base64 images)
      5. Calls Google Gemini for generation
      6. Returns the answer with structured citations
    """
    # Validate project exists
    project = db.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Convert history to list of dicts
    history_dicts = [{"role": m.role, "content": m.content} for m in request.history]

    try:
        result = rag_chat(
            query=request.message,
            project_id=project_id,
            document_id=request.document_id,
            top_k=request.top_k,
            include_images=request.include_images,
            chat_history=history_dicts,
            api_key=request.api_key,
        )

        return ChatResponse(
            answer=result["answer"],
            citations=[CitationItem(**c) for c in result["citations"]],
            context_count=result["context_count"],
            model=result["model"],
        )

    except ValueError as e:
        # Missing API key or configuration error
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        logger.exception(f"Chat failed for project {project_id}")
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")
