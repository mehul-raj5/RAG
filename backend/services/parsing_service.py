"""
RAG Pipeline — Parsing Service

Two-pass document parsing:
  1. Docling  → Structured Markdown (layout-aware, tables, reading order)
  2. PyMuPDF4LLM → Image extraction with local path references

The final output is:
  - A single .md file with the full document content
  - An /assets/ directory with all extracted images
  - Image references in the markdown point to the assets directory
"""
import logging
import uuid
from pathlib import Path

from backend import database as db

logger = logging.getLogger(__name__)


def parse_document(document_id: str, job_id: str, api_key: str = None) -> dict:
    """
    Run the full ingestion pipeline for a document:
      1. Docling parse → Markdown (0-30%)
      2. PyMuPDF4LLM → Image extraction (30-45%)
      3. Merge markdown + images (45-50%)
      4. Chunking → text/table/image chunks (50-65%)
      5. Embedding → BGE text + CLIP images (65-85%)
      6. Vector indexing → ChromaDB (85-90%)
      7. Knowledge graph → Neo4j entities + relations (90-95%)
      8. Finalize (95-100%)

    api_key: Gemini key for entity extraction (held in memory only).

    Returns dict with markdown_path, images, chunks, page_count.
    """
    doc = db.get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found")

    original_path = Path(doc["original_path"])
    if not original_path.exists():
        raise FileNotFoundError(f"Original file not found: {original_path}")

    # Directories for output
    doc_dir = original_path.parent.parent  # Go up from /original/ to /doc_id/
    markdown_dir = doc_dir / "markdown"
    assets_dir = doc_dir / "assets"
    markdown_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    markdown_output = markdown_dir / f"{original_path.stem}.md"

    # ── Phase 1: Docling — Layout-aware Markdown ───────
    db.update_ingestion_job(job_id, stage="docling_parsing", progress=5)
    logger.info(f"[{document_id}] Phase 1: Docling parsing...")

    docling_markdown = _parse_with_docling(original_path, assets_dir)
    db.update_ingestion_job(job_id, progress=30)

    # ── Phase 2: PyMuPDF4LLM — Image extraction ───────
    db.update_ingestion_job(job_id, stage="image_extraction", progress=32)
    logger.info(f"[{document_id}] Phase 2: PyMuPDF4LLM image extraction...")

    image_files, page_count = _extract_images_pymupdf(original_path, assets_dir)
    db.update_ingestion_job(job_id, progress=45)

    # ── Phase 3: Merge markdown + image refs ───────────
    db.update_ingestion_job(job_id, stage="merging", progress=47)
    logger.info(f"[{document_id}] Phase 3: Merging markdown with image references...")

    final_markdown = _merge_image_references(docling_markdown, image_files, assets_dir)
    markdown_output.write_text(final_markdown, encoding="utf-8")
    logger.info(f"[{document_id}] Markdown saved: {markdown_output}")

    # Register images in database
    registered_images = []
    for img_info in image_files:
        img_record = db.create_image(
            image_id=str(uuid.uuid4()),
            document_id=document_id,
            filename=img_info["filename"],
            local_path=str(img_info["path"]),
            page_number=img_info.get("page_number", 0),
            width=img_info.get("width", 0),
            height=img_info.get("height", 0),
        )
        registered_images.append(img_record)
    db.update_ingestion_job(job_id, progress=50)

    # ── Phase 4: Chunking ─────────────────────────────
    db.update_ingestion_job(job_id, stage="chunking", progress=52)
    logger.info(f"[{document_id}] Phase 4: Chunking markdown...")

    from backend.services.chunking_service import chunk_document, create_image_chunks

    text_table_chunks = chunk_document(document_id, final_markdown)
    image_chunks = create_image_chunks(document_id, registered_images, final_markdown)
    all_chunks = text_table_chunks + image_chunks

    db.update_ingestion_job(job_id, progress=65)
    logger.info(f"[{document_id}] Created {len(all_chunks)} chunks "
                f"({len(text_table_chunks)} text/table, {len(image_chunks)} image)")

    # ── Phase 5: Embedding ────────────────────────────
    db.update_ingestion_job(job_id, stage="embedding", progress=67)
    logger.info(f"[{document_id}] Phase 5: Generating embeddings...")

    from backend.services.embedding_service import EmbeddingService

    # Embed text/table chunks with BGE
    text_contents = [c["content"] for c in text_table_chunks]
    text_embeddings = []
    if text_contents:
        text_embeddings = EmbeddingService.embed_texts(text_contents)
        logger.info(f"[{document_id}] Generated {len(text_embeddings)} text embeddings "
                    f"(dim={len(text_embeddings[0]) if text_embeddings else 0})")

    db.update_ingestion_job(job_id, progress=75)

    # Embed image chunks with CLIP
    image_paths = [c["content"] for c in image_chunks]
    image_embeddings = []
    if image_paths:
        image_embeddings = EmbeddingService.embed_images(image_paths)
        logger.info(f"[{document_id}] Generated {len(image_embeddings)} image embeddings "
                    f"(dim={len(image_embeddings[0]) if image_embeddings else 0})")

    db.update_ingestion_job(job_id, progress=85)

    # ── Phase 6: Vector Indexing ──────────────────────
    db.update_ingestion_job(job_id, stage="indexing", progress=87)
    logger.info(f"[{document_id}] Phase 6: Indexing in ChromaDB...")

    from backend.services.vector_store import add_text_chunks, add_image_chunks

    if text_table_chunks and text_embeddings:
        add_text_chunks(text_table_chunks, text_embeddings)

    if image_chunks and image_embeddings:
        add_image_chunks(image_chunks, image_embeddings)

    db.update_ingestion_job(job_id, progress=90)

    # ── Phase 7: Knowledge Graph (best-effort) ────────
    # Entity/relation extraction → Neo4j. Skipped without failing the job
    # if Neo4j or the Gemini key is unavailable.
    logger.info(f"[{document_id}] Phase 7: Building knowledge graph...")

    from backend.services.graph_service import build_document_graph

    build_document_graph(document_id, doc["project_id"], text_table_chunks, api_key=api_key)

    db.update_ingestion_job(job_id, progress=95)

    # ── Done ──────────────────────────────────────────
    logger.info(f"[{document_id}] Ingestion pipeline complete.")

    return {
        "markdown_path": str(markdown_output),
        "images": registered_images,
        "chunks": all_chunks,
        "page_count": page_count,
    }


def _parse_with_docling(file_path: Path, assets_dir: Path) -> str:
    """
    Use Docling for layout-aware PDF → Markdown conversion.
    Handles tables, headers, reading order, and basic figure detection.
    """
    try:
        from docling.document_converter import DocumentConverter
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import PdfFormatOption

        pipeline_options = PdfPipelineOptions(
            do_table_structure=True,
            do_ocr=True,
            generate_picture_images=True,
            images_scale=2.0,
        )
        pipeline_options.table_structure_options.mode = TableFormerMode.ACCURATE

        converter = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_options)
            }
        )

        logger.info(f"Docling converting: {file_path}")
        result = converter.convert(str(file_path))
        markdown = result.document.export_to_markdown()

        # Also try to extract Docling-detected images
        try:
            from docling_core.types.doc import PictureItem

            for idx, (element, _level) in enumerate(result.document.iterate_items()):
                if isinstance(element, PictureItem):
                    try:
                        img = element.get_image(result.document)
                        if img:
                            img_filename = f"docling_fig_{idx}.png"
                            img_path = assets_dir / img_filename
                            img.save(str(img_path), "PNG")
                            logger.info(f"Docling extracted figure: {img_filename}")
                    except Exception as e:
                        logger.warning(f"Could not extract Docling figure {idx}: {e}")
        except ImportError:
            logger.info("docling_core not available for PictureItem extraction, skipping")

        return markdown

    except ImportError:
        logger.warning("Docling not installed. Using PyMuPDF4LLM as fallback for markdown.")
        return _fallback_pymupdf_markdown(file_path, assets_dir)
    except Exception as e:
        logger.error(f"Docling parsing failed: {e}. Falling back to PyMuPDF4LLM.")
        return _fallback_pymupdf_markdown(file_path, assets_dir)


def _fallback_pymupdf_markdown(file_path: Path, assets_dir: Path) -> str:
    """Fallback: Use PyMuPDF4LLM for Markdown if Docling fails."""
    import pymupdf4llm

    md_text = pymupdf4llm.to_markdown(
        str(file_path),
        write_images=True,
        image_path=str(assets_dir),
    )
    return md_text


def _extract_images_pymupdf(file_path: Path, assets_dir: Path) -> tuple[list[dict], int]:
    """
    Use PyMuPDF4LLM to extract images from the PDF.
    Returns (list of image info dicts, page_count).
    """
    try:
        import pymupdf4llm
        import fitz  # PyMuPDF

        # Get page count
        pdf_doc = fitz.open(str(file_path))
        page_count = len(pdf_doc)
        pdf_doc.close()

        # Extract with images written to assets_dir
        pymupdf4llm.to_markdown(
            str(file_path),
            write_images=True,
            image_path=str(assets_dir),
        )

        # Scan assets_dir for all images that were extracted
        image_files = []
        image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
        for img_path in sorted(assets_dir.iterdir()):
            if img_path.suffix.lower() in image_extensions:
                # Try to determine page number from filename
                page_num = _extract_page_number(img_path.name)
                width, height = _get_image_dimensions(img_path)
                image_files.append({
                    "filename": img_path.name,
                    "path": img_path,
                    "page_number": page_num,
                    "width": width,
                    "height": height,
                })

        logger.info(f"PyMuPDF4LLM extracted {len(image_files)} images from {page_count} pages")
        return image_files, page_count

    except ImportError:
        logger.warning("pymupdf4llm not installed. Skipping image extraction.")
        return [], 0
    except Exception as e:
        logger.error(f"PyMuPDF4LLM image extraction failed: {e}")
        return [], 0


def _extract_page_number(filename: str) -> int:
    """Try to extract page number from image filename patterns like 'page_3_img_1.png'."""
    import re
    # Common patterns: page-3, page_3, p3, img-3-1
    match = re.search(r'(?:page|p)[_-]?(\d+)', filename, re.IGNORECASE)
    if match:
        return int(match.group(1))
    # Try just extracting first number
    match = re.search(r'(\d+)', filename)
    if match:
        return int(match.group(1))
    return 0


def _get_image_dimensions(img_path: Path) -> tuple[int, int]:
    """Get image dimensions without heavy dependencies."""
    try:
        # Try using PyMuPDF's fitz for image info
        import fitz
        pix = fitz.Pixmap(str(img_path))
        w, h = pix.width, pix.height
        pix = None
        return w, h
    except Exception:
        return 0, 0


def _merge_image_references(docling_markdown: str, image_files: list[dict],
                            assets_dir: Path) -> str:
    """
    Ensure all extracted images are referenced in the markdown.
    If PyMuPDF extracted images that Docling didn't reference,
    append them at the end under an '## Extracted Figures' section.
    """
    markdown = docling_markdown

    # Collect filenames already referenced in markdown
    import re
    referenced = set(re.findall(r'!\[.*?\]\((.*?)\)', markdown))
    referenced_basenames = {Path(r).name for r in referenced}

    # Find unreferenced images
    unreferenced = [
        img for img in image_files
        if img["filename"] not in referenced_basenames
        and not img["filename"].startswith("docling_fig_")  # Skip Docling duplicates
    ]

    if unreferenced:
        markdown += "\n\n---\n\n## Extracted Figures\n\n"
        for img in unreferenced:
            rel_path = f"assets/{img['filename']}"
            page_info = f" (Page {img['page_number']})" if img.get("page_number") else ""
            markdown += f"![{img['filename']}{page_info}]({rel_path})\n\n"

    return markdown
