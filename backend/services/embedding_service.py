"""
RAG Pipeline — Embedding Service

Manages two embedding models (lazy-loaded singletons):
  1. BGE-small-en-v1.5 (384-dim) — for text and table chunks
  2. CLIP ViT-B-32 (512-dim)    — for image chunks and cross-modal query

Both run locally with zero API cost.
"""
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


class EmbeddingService:
    """Dual-model embedding service for text and images."""

    _text_model = None
    _clip_model = None

    TEXT_MODEL_NAME = "BAAI/bge-small-en-v1.5"
    CLIP_MODEL_NAME = "sentence-transformers/clip-ViT-B-32"

    TEXT_EMBEDDING_DIM = 384
    CLIP_EMBEDDING_DIM = 512

    # ── Model Loading (Lazy Singletons) ────────────────

    @classmethod
    def get_text_model(cls):
        """Load BGE text embedding model on first use."""
        if cls._text_model is None:
            logger.info(f"Loading text model: {cls.TEXT_MODEL_NAME}...")
            from sentence_transformers import SentenceTransformer
            cls._text_model = SentenceTransformer(cls.TEXT_MODEL_NAME)
            logger.info(f"Text model loaded. Dimension: {cls.TEXT_EMBEDDING_DIM}")
        return cls._text_model

    @classmethod
    def get_clip_model(cls):
        """Load CLIP model on first use."""
        if cls._clip_model is None:
            logger.info(f"Loading CLIP model: {cls.CLIP_MODEL_NAME}...")
            from sentence_transformers import SentenceTransformer
            cls._clip_model = SentenceTransformer(cls.CLIP_MODEL_NAME)
            logger.info(f"CLIP model loaded. Dimension: {cls.CLIP_EMBEDDING_DIM}")
        return cls._clip_model

    # ── Text Embedding ─────────────────────────────────

    @classmethod
    def embed_texts(cls, texts: list[str]) -> list[list[float]]:
        """
        Embed text/table chunks using BGE-small-en-v1.5.

        For BGE models, prepending an instruction can improve retrieval quality.
        We use the recommended query prefix for passages.
        """
        if not texts:
            return []

        model = cls.get_text_model()
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    @classmethod
    def embed_query_text(cls, query: str) -> list[float]:
        """
        Embed a search query using BGE text model.

        BGE recommends a prefix for queries (not for documents).
        """
        model = cls.get_text_model()
        # BGE query prefix for retrieval
        prefixed_query = f"Represent this sentence for searching relevant passages: {query}"
        embedding = model.encode(
            prefixed_query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    # ── Image Embedding (CLIP) ─────────────────────────

    @classmethod
    def embed_images(cls, image_paths: list[str]) -> list[list[float]]:
        """
        Embed images using CLIP ViT-B-32.
        Reads image files from disk and produces 512-dim vectors.
        """
        if not image_paths:
            return []

        from PIL import Image

        model = cls.get_clip_model()

        # Load images, skipping any that fail
        images = []
        valid_indices = []
        for i, path in enumerate(image_paths):
            try:
                img = Image.open(path).convert("RGB")
                images.append(img)
                valid_indices.append(i)
            except Exception as e:
                logger.warning(f"Could not load image {path}: {e}")

        if not images:
            return []

        embeddings = model.encode(
            images,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # Build result list with None for failed images
        result = [None] * len(image_paths)
        for idx, emb in zip(valid_indices, embeddings.tolist()):
            result[idx] = emb

        # Filter out None values
        return [e for e in result if e is not None]

    @classmethod
    def embed_query_for_images(cls, query: str) -> list[float]:
        """
        Embed a text query using CLIP's text encoder.
        This produces a vector in the same space as image embeddings,
        enabling cross-modal text→image search.
        """
        model = cls.get_clip_model()
        embedding = model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embedding.tolist()

    # ── Utilities ──────────────────────────────────────

    @classmethod
    def warmup(cls):
        """Pre-load both models. Call on startup to avoid first-request latency."""
        logger.info("Warming up embedding models...")
        cls.get_text_model()
        cls.get_clip_model()
        logger.info("Embedding models ready.")
