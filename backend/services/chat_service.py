"""
RAG Pipeline — Chat Service (Runtime RAG Coordinator)

Orchestrates the full retrieval-augmented generation flow:
  1. Dual-embed the user query (BGE text + CLIP text)
  2. Parallel scoped retrieval from both ChromaDB collections,
     enriched by multi-hop traversal of the Neo4j knowledge graph
  3. Context reconciliation — sort by page number
  4. Multi-modal LLM prompt assembly (text + base64 images)
  5. Generation via Google Gemini API (google-genai SDK)
"""
import logging
import os
from pathlib import Path

from google import genai
from google.genai import types

from backend.services.embedding_service import EmbeddingService
from backend.services import vector_store, graph_service

logger = logging.getLogger(__name__)

# ── Gemini Configuration ───────────────────────────────

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"

# System prompt for the RAG assistant
SYSTEM_PROMPT = """You are an expert project assistant with access to a curated knowledge base of uploaded documents.

Your job is to answer the user's question using ONLY the provided context (text sections, markdown tables, and images).

Rules:
1. Base your answer strictly on the retrieved context. Do not hallucinate or add information not present in the context.
2. When referencing a specific piece of context, include a citation using this exact HTML format:
   <cite data-ref="N" data-doc="DOCUMENT_NAME" data-page="PAGE_NUMBER" data-para="CHUNK_INDEX" data-relevance="RELEVANCE_SCORE" data-text="EXACT_SOURCE_TEXT">N</cite>
   where N is the citation number (1, 2, 3...).
3. Write clear, well-structured answers. Use markdown formatting for readability.
4. If the context does not contain enough information to answer, say so explicitly.
5. If images are provided in the context, reference them in your answer when relevant.
"""


def _get_client(api_key: str = None) -> genai.Client:
    """Get a configured Gemini client."""
    key = api_key or GEMINI_API_KEY or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        raise ValueError(
            "Gemini API key is missing. Please provide it in the UI pipeline settings."
        )
    return genai.Client(api_key=key)


def chat(query: str, project_id: str, document_id: str = None,
         top_k: int = 5, include_images: bool = True,
         chat_history: list[dict] = None, api_key: str = None) -> dict:
    """
    Execute the full RAG pipeline:
      1. Dual-embed the query
      2. Retrieve from both vector indices (scoped to project)
      3. Sort results by page number
      4. Build multi-modal prompt
      5. Call Gemini for generation

    Returns dict with: answer, citations, context_used
    """
    client = _get_client(api_key=api_key)

    # ── Step 1: Dual-Embedding Generation ─────────────
    logger.info(f"[RAG] Step 1: Generating dual embeddings for query...")

    text_query_embedding = EmbeddingService.embed_query_text(query)

    clip_query_embedding = None
    if include_images:
        clip_query_embedding = EmbeddingService.embed_query_for_images(query)

    # ── Step 2: Parallel Scoped Retrieval ─────────────
    logger.info(f"[RAG] Step 2: Searching vectors (project={project_id})...")

    text_results = vector_store.search_text(
        text_query_embedding, project_id=project_id, top_k=top_k
    )

    image_results = []
    if clip_query_embedding:
        image_results = vector_store.search_images(
            clip_query_embedding, project_id=project_id, top_k=top_k
        )

    # If document_id specified, filter results further
    if document_id:
        text_results = [r for r in text_results if r["metadata"].get("document_id") == document_id]
        image_results = [r for r in image_results if r["metadata"].get("document_id") == document_id]

    # ── Step 2b: Knowledge-Graph Expansion ────────────
    # Multi-hop traversal from entities in the question and the top vector
    # hits adds related chunks the embedding search missed.
    vector_ids = [r["id"] for r in text_results]
    graph_chunk_ids = graph_service.find_related_chunk_ids(
        query,
        project_id=project_id,
        seed_chunk_ids=vector_ids,
        exclude_ids=set(vector_ids),
        document_id=document_id,
    )
    graph_results = vector_store.get_text_chunks(graph_chunk_ids, text_query_embedding)
    text_results = text_results + graph_results

    logger.info(f"[RAG] Retrieved {len(text_results)} text chunks "
                f"({len(graph_results)} via graph), {len(image_results)} image chunks")

    # ── Step 3: Context Reconciliation ────────────────
    all_results = []

    for r in text_results:
        all_results.append({
            "type": r["metadata"].get("type", "text"),
            "content": r["content"],
            "page": r["metadata"].get("page", 0),
            "parent_header": r["metadata"].get("parent_header", ""),
            "document_id": r["metadata"].get("document_id", ""),
            "relevance": r.get("relevance", 0),
            "chunk_index": r["metadata"].get("chunk_index", 0),
        })

    for r in image_results:
        all_results.append({
            "type": "image",
            "content": r["content"],
            "page": r["metadata"].get("page", 0),
            "parent_header": r["metadata"].get("parent_header", ""),
            "document_id": r["metadata"].get("document_id", ""),
            "relevance": r.get("relevance", 0),
            "chunk_index": r["metadata"].get("chunk_index", 0),
        })

    # Sort by page number (chronological document order)
    all_results.sort(key=lambda x: (x["page"], x["chunk_index"]))

    # ── Step 4: Multi-Modal LLM Prompt Assembly ───────
    logger.info(f"[RAG] Step 4: Assembling prompt ({len(all_results)} context chunks)...")

    prompt_parts = _build_prompt_parts(query, all_results, chat_history)

    # ── Step 5: Gemini Generation ─────────────────────
    logger.info(f"[RAG] Step 5: Calling Gemini ({GEMINI_MODEL})...")

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt_parts,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.3,
        ),
    )

    answer = response.text
    logger.info(f"[RAG] Generation complete. Answer length: {len(answer)} chars")

    # Build citations list from context used
    citations = []
    for i, ctx in enumerate(all_results):
        citations.append({
            "ref": i + 1,
            "type": ctx["type"],
            "page": ctx["page"],
            "parent_header": ctx["parent_header"],
            "content_preview": ctx["content"][:200] if ctx["type"] != "image" else ctx["content"],
            "relevance": round(ctx["relevance"] * 100),
            "document_id": ctx["document_id"],
        })

    return {
        "answer": answer,
        "citations": citations,
        "context_count": len(all_results),
        "model": GEMINI_MODEL,
    }


def _build_prompt_parts(query: str, context_chunks: list[dict],
                        chat_history: list[dict] = None) -> list:
    """
    Build the multi-modal prompt payload for Gemini.

    Text/table chunks → raw markdown in prompt text.
    Image chunks → inline image Part objects.
    """
    parts = []

    # Build context text
    context_text = "## Retrieved Context\n\n"

    for i, chunk in enumerate(context_chunks):
        ref_num = i + 1

        if chunk["type"] == "image":
            # Add text label before the image
            context_text += f"[Context {ref_num} — Page {chunk['page']} Image"
            if chunk["parent_header"]:
                context_text += f", Section: {chunk['parent_header']}"
            context_text += f", Relevance: {round(chunk['relevance'] * 100)}%]:\n"

            # Flush accumulated text before adding image
            if context_text.strip():
                parts.append(types.Part.from_text(text=context_text))
                context_text = ""

            # Load and add image
            image_part = _load_image_part(chunk["content"])
            if image_part:
                parts.append(image_part)
            else:
                context_text += f"[Image not available: {chunk['content']}]\n"

            context_text += "\n"

        else:
            # Text or table chunk
            context_text += f"[Context {ref_num} — Page {chunk['page']}"
            if chunk["parent_header"]:
                context_text += f", Section: {chunk['parent_header']}"
            context_text += f", Type: {chunk['type']}, Relevance: {round(chunk['relevance'] * 100)}%]:\n"
            context_text += f"{chunk['content']}\n\n"

    # Add chat history if present
    if chat_history:
        context_text += "\n## Previous Conversation\n\n"
        for msg in chat_history[-6:]:
            role = "User" if msg.get("role") == "user" else "Assistant"
            context_text += f"**{role}:** {msg.get('content', '')}\n\n"

    # Add the current question
    context_text += f"\n## Current Question\n\n{query}"

    # Flush remaining text
    if context_text.strip():
        parts.append(types.Part.from_text(text=context_text))

    return parts


def _load_image_part(image_path: str):
    """Load an image file and return it as a Gemini Part."""
    path = Path(image_path)
    if not path.exists():
        logger.warning(f"Image not found: {image_path}")
        return None

    try:
        image_bytes = path.read_bytes()

        suffix = path.suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".bmp": "image/bmp",
            ".webp": "image/webp",
        }
        mime_type = mime_map.get(suffix, "image/png")

        return types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

    except Exception as e:
        logger.warning(f"Could not load image {image_path}: {e}")
        return None
