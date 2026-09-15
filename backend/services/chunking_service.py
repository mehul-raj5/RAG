"""
RAG Pipeline — Chunking Service

Takes Docling-generated Markdown and splits it into structured chunks:
  - Header-based splitting using MarkdownHeaderTextSplitter
  - Table detection via Markdown pipe syntax (|---|)
  - Metadata enrichment with parent headers and page estimation
"""
import logging
import re
import uuid
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter

from backend import database as db

logger = logging.getLogger(__name__)

# Headers to split on — Docling typically outputs ## for sections
HEADERS_TO_SPLIT_ON = [
    ("#", "Header 1"),
    ("##", "Header 2"),
    ("###", "Header 3"),
    ("####", "Header 4"),
]


def chunk_document(document_id: str, markdown_content: str) -> list[dict]:
    """
    Split a document's Markdown content into chunks.

    Each chunk gets:
      - type: 'text' | 'table'
      - content: the raw text/table markdown
      - parent_header: hierarchical header chain (e.g. "Section 1 > Subsection A")
      - page_number: estimated from position in document
      - metadata: JSON with extra info

    Returns list of created chunk records.
    """
    doc = db.get_document(document_id)
    if not doc:
        raise ValueError(f"Document {document_id} not found")

    # Delete existing chunks for this document (re-chunking)
    db.delete_chunks_by_document(document_id)

    # Split by markdown headers
    splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=HEADERS_TO_SPLIT_ON,
        strip_headers=False,
    )

    header_splits = splitter.split_text(markdown_content)
    total_chars = len(markdown_content)
    page_count = doc.get("page_count", 1) or 1

    created_chunks = []

    for idx, split in enumerate(header_splits):
        content = split.page_content.strip()
        if not content:
            continue

        # Determine chunk type
        chunk_type = _detect_chunk_type(content)

        # Build parent header from metadata
        parent_header = _build_parent_header(split.metadata)

        # Estimate page number based on position in document
        # Find approximate position of this content in original markdown
        content_start = markdown_content.find(content[:50]) if len(content) >= 50 else markdown_content.find(content)
        if content_start >= 0 and total_chars > 0:
            position_ratio = content_start / total_chars
            page_number = max(1, int(position_ratio * page_count) + 1)
        else:
            page_number = 1

        # Build metadata
        metadata = {
            "char_count": len(content),
            "token_estimate": len(content) // 4,  # Rough estimate
        }

        if chunk_type == "table":
            row_count, col_count = _count_table_dimensions(content)
            metadata["row_count"] = row_count
            metadata["col_count"] = col_count

        # Create chunk record in DB
        chunk_id = str(uuid.uuid4())
        chunk = db.create_chunk(
            chunk_id=chunk_id,
            document_id=document_id,
            chunk_index=idx,
            chunk_type=chunk_type,
            content=content,
            page_number=page_number,
            parent_header=parent_header,
            metadata=metadata,
        )
        created_chunks.append(chunk)

    logger.info(
        f"Chunked document {document_id}: "
        f"{len(created_chunks)} chunks "
        f"({sum(1 for c in created_chunks if c['type'] == 'text')} text, "
        f"{sum(1 for c in created_chunks if c['type'] == 'table')} table)"
    )

    return created_chunks


def create_image_chunks(document_id: str, image_records: list[dict],
                        markdown_content: str) -> list[dict]:
    """
    Create chunk records for extracted images.

    Each image chunk stores the image path as content and includes
    metadata about its surrounding context (nearest header, page number).
    """
    created_chunks = []

    for idx, img in enumerate(image_records):
        # Find nearest parent header for this image based on page number
        parent_header = _find_nearest_header_for_page(
            markdown_content, img.get("page_number", 0)
        )

        # Build metadata
        metadata = {
            "image_width": img.get("width", 0),
            "image_height": img.get("height", 0),
            "original_filename": img.get("filename", ""),
        }

        # Content is the image path (relative)
        content = img.get("local_path", img.get("filename", ""))

        chunk_id = str(uuid.uuid4())
        chunk = db.create_chunk(
            chunk_id=chunk_id,
            document_id=document_id,
            chunk_index=1000 + idx,  # Image chunks indexed after text
            chunk_type="image",
            content=content,
            page_number=img.get("page_number", 0),
            parent_header=parent_header,
            metadata=metadata,
        )
        created_chunks.append(chunk)

    logger.info(f"Created {len(created_chunks)} image chunks for document {document_id}")
    return created_chunks


# ── Internal Helpers ───────────────────────────────────

def _detect_chunk_type(content: str) -> str:
    """Detect if a chunk contains a Markdown table."""
    # Look for markdown table separator pattern: |---|
    if re.search(r'\|[\s-]+\|', content) and content.count('|') >= 4:
        return "table"
    return "text"


def _build_parent_header(metadata: dict) -> str:
    """Build a hierarchical header string from split metadata."""
    headers = []
    for key in ["Header 1", "Header 2", "Header 3", "Header 4"]:
        if key in metadata and metadata[key]:
            headers.append(metadata[key])
    return " > ".join(headers) if headers else ""


def _count_table_dimensions(content: str) -> tuple[int, int]:
    """Count rows and columns in a Markdown table."""
    lines = content.strip().split("\n")
    table_lines = [l for l in lines if l.strip().startswith("|")]

    if not table_lines:
        return 0, 0

    # Rows = table lines minus the separator line
    separator_lines = [l for l in table_lines if re.match(r'^\|[\s:-]+\|', l.strip())]
    row_count = len(table_lines) - len(separator_lines)

    # Columns = count pipes in first data row minus 1
    if table_lines:
        col_count = max(0, table_lines[0].count("|") - 1)
    else:
        col_count = 0

    return row_count, col_count


def _find_nearest_header_for_page(markdown_content: str, page_number: int) -> str:
    """
    Find the nearest section header for a given page number.
    Uses position estimation within the markdown.
    """
    if not markdown_content or page_number <= 0:
        return ""

    lines = markdown_content.split("\n")
    total_lines = len(lines)

    # Estimate which line corresponds to this page
    # (rough: divide total lines by page count)
    headers = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#"):
            # Extract header text
            header_text = stripped.lstrip("#").strip()
            if header_text:
                headers.append((i, header_text))

    if not headers:
        return ""

    # Return the last header found (most recent context)
    return headers[-1][1] if headers else ""
