"""
RAG Pipeline — Vector Store Service

Split-index architecture using ChromaDB:
  - text_vectors collection: text + table chunks (384-dim, BGE embeddings)
  - image_vectors collection: image chunks (512-dim, CLIP embeddings)

Both collections use cosine similarity for search.
"""
import logging
from pathlib import Path

import chromadb

from backend.config import DATA_DIR

logger = logging.getLogger(__name__)

# ChromaDB persistent storage path
CHROMA_DIR = DATA_DIR / "chromadb"
CHROMA_DIR.mkdir(parents=True, exist_ok=True)

# Singleton client
_client = None


def _get_client() -> chromadb.ClientAPI:
    """Get or create the ChromaDB persistent client."""
    global _client
    if _client is None:
        logger.info(f"Initializing ChromaDB at: {CHROMA_DIR}")
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def _get_text_collection():
    """Get or create the text_vectors collection (384-dim, cosine)."""
    client = _get_client()
    return client.get_or_create_collection(
        name="text_vectors",
        metadata={"hnsw:space": "cosine"},
    )


def _get_image_collection():
    """Get or create the image_vectors collection (512-dim, cosine)."""
    client = _get_client()
    return client.get_or_create_collection(
        name="image_vectors",
        metadata={"hnsw:space": "cosine"},
    )


# ── Add Chunks ─────────────────────────────────────────

def add_text_chunks(chunks: list[dict], embeddings: list[list[float]]):
    """
    Add text/table chunks to the text_vectors collection.

    Args:
        chunks: list of chunk dicts from the database
        embeddings: corresponding BGE embeddings (384-dim)
    """
    if not chunks or not embeddings:
        return

    collection = _get_text_collection()

    ids = [c["id"] for c in chunks]
    documents = [c["content"] for c in chunks]
    metadatas = [
        {
            "project_id": _get_project_id(c),
            "document_id": c["document_id"],
            "page": c.get("page_number", 0),
            "type": c.get("type", "text"),
            "parent_header": c.get("parent_header", ""),
            "embedding_engine": "bge-small-en-v1.5",
            "chunk_index": c.get("chunk_index", 0),
        }
        for c in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    logger.info(f"Added {len(chunks)} text/table chunks to text_vectors")


def add_image_chunks(chunks: list[dict], embeddings: list[list[float]]):
    """
    Add image chunks to the image_vectors collection.

    Args:
        chunks: list of image chunk dicts from the database
        embeddings: corresponding CLIP embeddings (512-dim)
    """
    if not chunks or not embeddings:
        return

    collection = _get_image_collection()

    ids = [c["id"] for c in chunks]
    documents = [c["content"] for c in chunks]  # Image path as "document"
    metadatas = [
        {
            "project_id": _get_project_id(c),
            "document_id": c["document_id"],
            "page": c.get("page_number", 0),
            "type": "image",
            "parent_header": c.get("parent_header", ""),
            "embedding_engine": "clip-ViT-B-32",
            "chunk_index": c.get("chunk_index", 0),
        }
        for c in chunks
    ]

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    logger.info(f"Added {len(chunks)} image chunks to image_vectors")


# ── Search ─────────────────────────────────────────────

def search_text(query_embedding: list[float], project_id: str = None,
                top_k: int = 5) -> list[dict]:
    """
    Search the text_vectors collection.

    Args:
        query_embedding: BGE embedding of the query (384-dim)
        project_id: optional filter by project
        top_k: number of results

    Returns list of dicts with: id, content, metadata, distance
    """
    collection = _get_text_collection()

    where_filter = None
    if project_id:
        where_filter = {"project_id": project_id}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    return _format_results(results)


def search_images(query_embedding: list[float], project_id: str = None,
                  top_k: int = 5) -> list[dict]:
    """
    Search the image_vectors collection using a CLIP text embedding.

    Args:
        query_embedding: CLIP text embedding of the query (512-dim)
        project_id: optional filter by project
        top_k: number of results

    Returns list of dicts with: id, content (image path), metadata, distance
    """
    collection = _get_image_collection()

    where_filter = None
    if project_id:
        where_filter = {"project_id": project_id}

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        where=where_filter,
        include=["documents", "metadatas", "distances"],
    )

    return _format_results(results)


def search_all(text_query_embedding: list[float],
               clip_query_embedding: list[float],
               project_id: str = None,
               top_k: int = 5) -> dict:
    """
    Dual search: query both text and image collections simultaneously.
    Returns merged results from both indices.

    Args:
        text_query_embedding: BGE embedding for text search (384-dim)
        clip_query_embedding: CLIP embedding for image search (512-dim)
        project_id: optional filter
        top_k: results per collection

    Returns dict with 'text_results' and 'image_results' lists.
    """
    text_results = search_text(text_query_embedding, project_id, top_k)
    image_results = search_images(clip_query_embedding, project_id, top_k)

    return {
        "text_results": text_results,
        "image_results": image_results,
    }


def get_text_chunks(chunk_ids: list[str], query_embedding: list[float]) -> list[dict]:
    """
    Fetch text/table chunks by id (e.g. chunks found via the knowledge graph)
    and score them against the query like a vector hit.

    Embeddings are L2-normalized, so cosine similarity is the dot product —
    the same relevance scale search_text reports.
    """
    if not chunk_ids:
        return []

    collection = _get_text_collection()
    results = collection.get(
        ids=chunk_ids,
        include=["documents", "metadatas", "embeddings"],
    )

    by_id = {}
    for i, chunk_id in enumerate(results.get("ids", [])):
        embedding = results["embeddings"][i]
        similarity = float(sum(a * b for a, b in zip(query_embedding, embedding)))
        by_id[chunk_id] = {
            "id": chunk_id,
            "content": results["documents"][i],
            "metadata": results["metadatas"][i],
            "distance": round(1.0 - similarity, 4),
            "relevance": round(similarity, 4),
        }

    # Keep the caller's (graph) ranking
    return [by_id[c] for c in chunk_ids if c in by_id]


# ── Delete ─────────────────────────────────────────────

def delete_document_vectors(document_id: str):
    """Remove all vectors for a document from both collections."""
    try:
        text_col = _get_text_collection()
        text_col.delete(where={"document_id": document_id})
        logger.info(f"Deleted text vectors for document {document_id}")
    except Exception as e:
        logger.warning(f"Could not delete text vectors for {document_id}: {e}")

    try:
        image_col = _get_image_collection()
        image_col.delete(where={"document_id": document_id})
        logger.info(f"Deleted image vectors for document {document_id}")
    except Exception as e:
        logger.warning(f"Could not delete image vectors for {document_id}: {e}")


def get_collection_stats() -> dict:
    """Get counts for both collections."""
    text_col = _get_text_collection()
    image_col = _get_image_collection()
    return {
        "text_vectors_count": text_col.count(),
        "image_vectors_count": image_col.count(),
    }


# ── Helpers ────────────────────────────────────────────

def _format_results(results: dict) -> list[dict]:
    """Convert ChromaDB query results to a clean list of dicts."""
    if not results or not results.get("ids") or not results["ids"][0]:
        return []

    formatted = []
    for i in range(len(results["ids"][0])):
        formatted.append({
            "id": results["ids"][0][i],
            "content": results["documents"][0][i] if results.get("documents") else "",
            "metadata": results["metadatas"][0][i] if results.get("metadatas") else {},
            "distance": results["distances"][0][i] if results.get("distances") else 0.0,
            "relevance": round(1.0 - results["distances"][0][i], 4) if results.get("distances") else 1.0,
        })

    return formatted


def _get_project_id(chunk: dict) -> str:
    """Get project_id for a chunk by looking up its document."""
    from backend import database as db
    doc = db.get_document(chunk["document_id"])
    return doc["project_id"] if doc else ""
