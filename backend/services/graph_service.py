"""
RAG Pipeline — Graph Service (Neo4j Knowledge Graph)

Builds and queries a knowledge graph alongside the vector indices:
  1. Ingestion: Gemini extracts entities + relationships from text/table chunks
     (batched, JSON structured output) → written to Neo4j
  2. Query: seed entities (named in the question + mentioned in top vector hits)
     → multi-hop traversal over RELATED edges → chunks that enrich vector results

Graph model:
  (:Entity {key, name, norm, type, project_id, mentions})-[:MENTIONED_IN]->(:Chunk {id, document_id, project_id, page, chunk_index})
  (:Entity)-[:RELATED {type, document_id}]->(:Entity)

Everything here is best-effort: if Neo4j or Gemini is unavailable, callers get
None / [] and the pipeline falls back to vector-only retrieval.

Hub entities (mentioned in more than GRAPH_HUB_MENTION_LIMIT chunks, e.g. a
product name repeated on every page) are never seeds or traversal hops: they
connect everything, add noise, and make multi-hop expansion explode.
"""
import logging
import os
import re
import time

from pydantic import BaseModel

from backend.config import (
    NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD,
    GRAPH_EXTRACTION_BATCH, GRAPH_MAX_HOPS, GRAPH_EXPANSION_LIMIT,
    GRAPH_HUB_MENTION_LIMIT,
)

logger = logging.getLogger(__name__)

EXTRACTION_MODEL = "gemini-2.5-flash"
MAX_CHUNK_CHARS = 4000             # Truncate long chunks sent for extraction
MIN_ENTITY_NAME_LEN = 3            # Skip short names like "AI" when matching questions
MAX_SEED_ENTITIES = 15
PATHS_PER_SEED = 200               # Caps entities reached from one seed
CHUNKS_PER_ENTITY = 10             # Caps chunks one reached entity contributes
RETRY_DELAYS = [10, 30, 60]        # Seconds, for Gemini rate limits (429); runs in the background
DRIVER_RETRY_SECONDS = 30          # Don't hammer an unreachable Neo4j

EXTRACTION_PROMPT = """Extract a knowledge graph from the numbered document chunks below.

For each chunk, list:
- entities: specific named things (people, organizations, products, systems, components,
  methods, concepts, places, metrics). Use the canonical name as written; skip generic words.
- relations: directed links between entities in the SAME chunk, with a short lowercase
  verb phrase as type (e.g. "uses", "part of", "developed by", "measured by").

Return one item per chunk, with its chunk number. Only include facts stated in the text.

"""


# ── Structured Output Schema ───────────────────────────

class ExtractedEntity(BaseModel):
    name: str
    type: str


class ExtractedRelation(BaseModel):
    source: str
    target: str
    type: str


class ChunkGraph(BaseModel):
    chunk: int
    entities: list[ExtractedEntity]
    relations: list[ExtractedRelation]


# ── Driver (lazy, failure-tolerant singleton) ──────────

_driver = None
_last_failure = 0.0


def _get_driver():
    """Return a connected Neo4j driver, or None if the graph is unavailable."""
    global _driver, _last_failure

    if _driver is not None:
        return _driver
    if not NEO4J_PASSWORD:
        return None
    if time.time() - _last_failure < DRIVER_RETRY_SECONDS:
        return None

    try:
        from neo4j import GraphDatabase

        driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
        driver.verify_connectivity()
        _ensure_schema(driver)
        _driver = driver
        logger.info(f"Connected to Neo4j at {NEO4J_URI}")
        return _driver
    except Exception as e:
        _last_failure = time.time()
        logger.warning(f"Neo4j unavailable ({e}); continuing without the knowledge graph")
        return None


def _ensure_schema(driver):
    """Uniqueness constraints (also create the lookup indexes)."""
    with driver.session() as session:
        session.run(
            "CREATE CONSTRAINT entity_key IF NOT EXISTS "
            "FOR (e:Entity) REQUIRE e.key IS UNIQUE"
        )
        session.run(
            "CREATE CONSTRAINT chunk_id IF NOT EXISTS "
            "FOR (c:Chunk) REQUIRE c.id IS UNIQUE"
        )


def is_available() -> bool:
    return _get_driver() is not None


# ── Ingestion: Build Graph ─────────────────────────────

def build_document_graph(document_id: str, project_id: str, chunks: list[dict],
                         api_key: str = None) -> dict | None:
    """
    Extract entities/relations from a document's text and table chunks and
    write them to Neo4j. Replaces any previous graph for the document.

    Never raises: returns stats on success, None if the graph step was skipped.
    """
    try:
        driver = _get_driver()
        if driver is None:
            return None

        key = api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            logger.warning(f"[{document_id}] No Gemini API key; skipping knowledge graph")
            return None

        # Re-ingestion creates new chunk ids, so clear the old graph first
        delete_document_graph(document_id)

        graph_chunks = [c for c in chunks if c.get("type") in ("text", "table") and c.get("content")]
        if not graph_chunks:
            return None

        extracted = _extract_graph(graph_chunks, key)

        # Flatten into rows for UNWIND writes
        chunk_rows, mention_rows, relation_rows = [], [], []
        for chunk in graph_chunks:
            chunk_rows.append({
                "id": chunk["id"],
                "page": chunk.get("page_number", 0),
                "chunk_index": chunk.get("chunk_index", 0),
            })

        for chunk_id, graph in extracted.items():
            names = {}
            for ent in graph.entities:
                norm = _normalize(ent.name)
                if norm:
                    names[norm] = (ent.name.strip(), ent.type.strip().lower() or "concept")
            for rel in graph.relations:
                # Relation endpoints become entities of the chunk if the model forgot them
                for name in (rel.source, rel.target):
                    norm = _normalize(name)
                    if norm and norm not in names:
                        names[norm] = (name.strip(), "concept")
                src, dst = _normalize(rel.source), _normalize(rel.target)
                rel_type = rel.type.strip().lower()[:60]
                if src and dst and src != dst and rel_type:
                    relation_rows.append({
                        "src": _entity_key(project_id, src),
                        "dst": _entity_key(project_id, dst),
                        "type": rel_type,
                    })
            for norm, (display, ent_type) in names.items():
                mention_rows.append({
                    "key": _entity_key(project_id, norm),
                    "name": display,
                    "norm": norm,
                    "type": ent_type,
                    "chunk_id": chunk_id,
                })

        with driver.session() as session:
            session.execute_write(
                _write_graph, project_id, document_id, chunk_rows, mention_rows, relation_rows
            )

        stats = {
            "chunks": len(chunk_rows),
            "entities": len({m["key"] for m in mention_rows}),
            "relations": len(relation_rows),
        }
        logger.info(f"[{document_id}] Knowledge graph built: {stats}")
        return stats

    except Exception:
        logger.exception(f"[{document_id}] Knowledge graph build failed; continuing without it")
        return None


def _write_graph(tx, project_id, document_id, chunk_rows, mention_rows, relation_rows):
    tx.run(
        """
        UNWIND $rows AS row
        MERGE (c:Chunk {id: row.id})
        SET c.document_id = $document_id, c.project_id = $project_id,
            c.page = row.page, c.chunk_index = row.chunk_index
        """,
        rows=chunk_rows, document_id=document_id, project_id=project_id,
    )
    tx.run(
        """
        UNWIND $rows AS row
        MERGE (e:Entity {key: row.key})
          ON CREATE SET e.name = row.name, e.norm = row.norm,
                        e.type = row.type, e.project_id = $project_id
        WITH e, row
        MATCH (c:Chunk {id: row.chunk_id})
        MERGE (e)-[:MENTIONED_IN]->(c)
        """,
        rows=mention_rows, project_id=project_id,
    )
    tx.run(
        """
        UNWIND $rows AS row
        MATCH (a:Entity {key: row.src}), (b:Entity {key: row.dst})
        MERGE (a)-[:RELATED {type: row.type, document_id: $document_id}]->(b)
        """,
        rows=relation_rows, document_id=document_id,
    )
    _refresh_mention_counts(tx, project_id)


def _refresh_mention_counts(tx, project_id: str):
    """Store each entity's chunk-mention count, used to skip hub entities."""
    tx.run(
        """
        MATCH (e:Entity {project_id: $project_id})
        SET e.mentions = COUNT { (e)-[:MENTIONED_IN]->() }
        """,
        project_id=project_id,
    )


def _extract_graph(chunks: list[dict], api_key: str) -> dict[str, ChunkGraph]:
    """
    Batch chunks through Gemini; returns {chunk_id: ChunkGraph}.
    A batch that still fails after retries is skipped, keeping a partial graph.
    """
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    results = {}

    for start in range(0, len(chunks), GRAPH_EXTRACTION_BATCH):
        batch = chunks[start:start + GRAPH_EXTRACTION_BATCH]

        prompt = EXTRACTION_PROMPT
        for i, chunk in enumerate(batch, start=1):
            prompt += f"### Chunk {i}\n{chunk['content'][:MAX_CHUNK_CHARS]}\n\n"

        try:
            response = _generate_with_retry(
                client,
                model=EXTRACTION_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                    response_schema=list[ChunkGraph],
                ),
            )
        except Exception as e:
            logger.warning(f"Graph extraction failed for chunks {start + 1}-{start + len(batch)}: {e}")
            continue

        parsed = response.parsed or []
        for item in parsed:
            if 1 <= item.chunk <= len(batch):
                results[batch[item.chunk - 1]["id"]] = item

    return results


def _generate_with_retry(client, **kwargs):
    """Call Gemini, backing off on rate limits (429) and transient 5xx errors."""
    from google.genai import errors

    for delay in RETRY_DELAYS + [None]:
        try:
            return client.models.generate_content(**kwargs)
        except errors.APIError as e:
            retryable = e.code == 429 or (e.code or 0) >= 500
            if not retryable or delay is None:
                raise
            logger.info(f"Gemini returned {e.code}; retrying in {delay}s")
            time.sleep(delay)


# ── Query: Multi-Hop Expansion ─────────────────────────

def find_related_chunk_ids(query: str, project_id: str, seed_chunk_ids: list[str],
                           exclude_ids: set[str], document_id: str = None,
                           limit: int = GRAPH_EXPANSION_LIMIT) -> list[str]:
    """
    Find chunks connected to the question through the knowledge graph.

    Seeds: entities named in the question first, then entities mentioned in the
    top vector hits. From each seed, traverse up to GRAPH_MAX_HOPS RELATED edges
    and collect the chunks that mention the reached entities. Ranked by fewest
    hops, then by how many seeds reach the chunk.

    Never raises: returns [] when the graph is unavailable.
    """
    try:
        driver = _get_driver()
        if driver is None:
            return []

        with driver.session() as session:
            seed_keys = _question_entity_keys(session, query, project_id)
            if len(seed_keys) < MAX_SEED_ENTITIES and seed_chunk_ids:
                records = session.run(
                    """
                    MATCH (e:Entity)-[:MENTIONED_IN]->(c:Chunk)
                    WHERE c.id IN $chunk_ids AND e.mentions <= $hub_limit
                    RETURN e.key AS key, count(c) AS hits, e.mentions AS mentions
                    ORDER BY hits DESC, mentions ASC
                    """,
                    chunk_ids=seed_chunk_ids, hub_limit=GRAPH_HUB_MENTION_LIMIT,
                )
                for r in records:
                    if r["key"] not in seed_keys:
                        seed_keys.append(r["key"])
            seed_keys = seed_keys[:MAX_SEED_ENTITIES]

            if not seed_keys:
                return []

            records = session.run(
                f"""
                MATCH (s:Entity) WHERE s.key IN $seed_keys
                CALL (s) {{
                    // Quantified path: the hub filter prunes during expansion
                    MATCH p = (s) ((:Entity)-[:RELATED]-(n:Entity WHERE n.mentions <= $hub_limit)){{0,{int(GRAPH_MAX_HOPS)}}} (e:Entity)
                    WITH e, min(length(p)) AS hops
                    RETURN e, hops
                    ORDER BY hops ASC
                    LIMIT {int(PATHS_PER_SEED)}
                }}
                CALL (e) {{
                    MATCH (e)-[:MENTIONED_IN]->(c:Chunk)
                    WHERE c.project_id = $project_id
                      AND NOT c.id IN $exclude_ids
                      AND ($document_id IS NULL OR c.document_id = $document_id)
                    RETURN c
                    LIMIT {int(CHUNKS_PER_ENTITY)}
                }}
                RETURN c.id AS chunk_id, min(hops) AS hops, count(DISTINCT s) AS seeds
                ORDER BY hops ASC, seeds DESC
                LIMIT $limit
                """,
                seed_keys=seed_keys,
                project_id=project_id,
                hub_limit=GRAPH_HUB_MENTION_LIMIT,
                exclude_ids=list(exclude_ids),
                document_id=document_id,
                limit=limit,
            )
            chunk_ids = [r["chunk_id"] for r in records]

        logger.info(f"[Graph] {len(seed_keys)} seed entities → {len(chunk_ids)} related chunks")
        return chunk_ids

    except Exception:
        logger.exception("[Graph] Expansion failed; using vector results only")
        return []


def _question_entity_keys(session, query: str, project_id: str) -> list[str]:
    """Entities whose names appear in the question as whole words."""
    norm_query = _normalize(query)
    if not norm_query:
        return []

    records = session.run(
        """
        MATCH (e:Entity {project_id: $project_id})
        WHERE size(e.norm) >= $min_len AND $question CONTAINS e.norm
          AND e.mentions <= $hub_limit
        RETURN e.key AS key, e.norm AS norm
        """,
        project_id=project_id, question=norm_query, min_len=MIN_ENTITY_NAME_LEN,
        hub_limit=GRAPH_HUB_MENTION_LIMIT,
    )
    padded = f" {norm_query} "
    matches = [r for r in records if f" {r['norm']} " in padded]
    # Longer names are more specific ("vision transformer" before "transformer")
    matches.sort(key=lambda r: len(r["norm"]), reverse=True)
    return [r["key"] for r in matches]


# ── Delete ─────────────────────────────────────────────

def delete_document_graph(document_id: str):
    """Remove a document's chunks and relations, then entities left unmentioned."""
    try:
        driver = _get_driver()
        if driver is None:
            return
        with driver.session() as session:
            record = session.run(
                "MATCH (c:Chunk {document_id: $id}) RETURN c.project_id AS pid LIMIT 1",
                id=document_id,
            ).single()
            session.run("MATCH (c:Chunk {document_id: $id}) DETACH DELETE c", id=document_id)
            session.run("MATCH ()-[r:RELATED {document_id: $id}]->() DELETE r", id=document_id)
            session.run("MATCH (e:Entity) WHERE NOT (e)-[:MENTIONED_IN]->() DETACH DELETE e")
            if record:
                session.execute_write(_refresh_mention_counts, record["pid"])
    except Exception as e:
        logger.warning(f"Could not delete graph for document {document_id}: {e}")


def delete_project_graph(project_id: str):
    """Remove every graph node that belongs to a project."""
    try:
        driver = _get_driver()
        if driver is None:
            return
        with driver.session() as session:
            session.run("MATCH (n) WHERE n.project_id = $id DETACH DELETE n", id=project_id)
    except Exception as e:
        logger.warning(f"Could not delete graph for project {project_id}: {e}")


def get_graph_stats(project_id: str = None) -> dict:
    """Node/edge counts, optionally scoped to one project."""
    driver = _get_driver()
    if driver is None:
        return {"available": False}
    with driver.session() as session:
        record = session.run(
            """
            CALL () {
                MATCH (e:Entity) WHERE $pid IS NULL OR e.project_id = $pid
                RETURN count(e) AS entities
            }
            CALL () {
                MATCH (c:Chunk) WHERE $pid IS NULL OR c.project_id = $pid
                RETURN count(c) AS chunks
            }
            CALL () {
                MATCH (a:Entity)-[r:RELATED]->() WHERE $pid IS NULL OR a.project_id = $pid
                RETURN count(r) AS relations
            }
            RETURN entities, chunks, relations
            """,
            pid=project_id,
        ).single()
    return {"available": True, **dict(record)}


# ── Helpers ────────────────────────────────────────────

def _normalize(name: str) -> str:
    """Lowercase, drop punctuation, collapse whitespace: 'Vision-Transformer (ViT)' → 'vision transformer vit'."""
    text = re.sub(r"[^\w\s]", " ", (name or "").lower())
    return re.sub(r"\s+", " ", text).strip()


def _entity_key(project_id: str, norm: str) -> str:
    return f"{project_id}::{norm}"
