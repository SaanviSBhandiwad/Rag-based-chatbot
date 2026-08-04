"""Retrieval queries against document_chunks.

Two modes:
  * dense  — pure pgvector cosine similarity (default)
  * hybrid — dense + Postgres full-text ranking, fused with Reciprocal Rank Fusion

Hybrid matters for SOP corpora because employees search for exact tokens that
embeddings smooth over: form codes, SKU prefixes, "Form 27B", "SOP-114".
"""

from __future__ import annotations

import logging
from typing import Any

from config import settings
from data_layer.db import connection, to_vector_literal

LOGGER = logging.getLogger(__name__)

# Standard RRF damping constant; keeps any single ranker from dominating.
RRF_K = 60

_CHUNK_COLUMNS = """
    c.id::text            AS chunk_id,
    c.document_id::text   AS document_id,
    c.chunk_index,
    c.content,
    c.page_number,
    c.section,
    c.metadata,
    d.filename,
    d.doc_type
"""


def dense_search(
    query_embedding: list[float],
    top_k: int | None = None,
    doc_types: list[str] | None = None,
) -> list[dict[str, Any]]:
    top_k = top_k or settings.RETRIEVAL_TOP_K
    vec = to_vector_literal(query_embedding)

    type_filter = "AND d.doc_type = ANY(%(doc_types)s)" if doc_types else ""

    sql = f"""
        SELECT {_CHUNK_COLUMNS},
               1 - (c.embedding <=> %(vec)s::vector) AS score,
               1 - (c.embedding <=> %(vec)s::vector) AS vector_score
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.embedding IS NOT NULL
        {type_filter}
        ORDER BY c.embedding <=> %(vec)s::vector
        LIMIT %(k)s
    """

    with connection() as conn:
        rows = conn.execute(
            sql, {"vec": vec, "k": top_k, "doc_types": doc_types}
        ).fetchall()
    return rows


def hybrid_search(
    query_embedding: list[float],
    query_text: str,
    top_k: int | None = None,
    candidate_k: int | None = None,
    doc_types: list[str] | None = None,
) -> list[dict[str, Any]]:
    top_k = top_k or settings.RETRIEVAL_TOP_K
    candidate_k = candidate_k or settings.RETRIEVAL_CANDIDATE_K
    vec = to_vector_literal(query_embedding)

    type_filter = "AND d.doc_type = ANY(%(doc_types)s)" if doc_types else ""

    sql = f"""
        WITH dense AS (
            SELECT c.id,
                   ROW_NUMBER() OVER (ORDER BY c.embedding <=> %(vec)s::vector) AS rank,
                   1 - (c.embedding <=> %(vec)s::vector) AS similarity
            FROM document_chunks c
            WHERE c.embedding IS NOT NULL
            ORDER BY c.embedding <=> %(vec)s::vector
            LIMIT %(cand)s
        ),
        keyword AS (
            SELECT c.id,
                   ROW_NUMBER() OVER (
                       ORDER BY ts_rank_cd(c.content_tsv, q.query) DESC
                   ) AS rank
            FROM document_chunks c,
                 websearch_to_tsquery('english', %(text)s) AS q(query)
            WHERE c.content_tsv @@ q.query
            ORDER BY ts_rank_cd(c.content_tsv, q.query) DESC
            LIMIT %(cand)s
        ),
        fused AS (
            SELECT COALESCE(dense.id, keyword.id) AS id,
                   COALESCE(1.0 / (%(rrf)s + dense.rank), 0.0)
                     + COALESCE(1.0 / (%(rrf)s + keyword.rank), 0.0) AS score,
                   dense.similarity AS vector_score
            FROM dense
            FULL OUTER JOIN keyword ON keyword.id = dense.id
        )
        SELECT {_CHUNK_COLUMNS},
               fused.score,
               fused.vector_score
        FROM fused
        JOIN document_chunks c ON c.id = fused.id
        JOIN documents d ON d.id = c.document_id
        WHERE TRUE {type_filter}
        ORDER BY fused.score DESC
        LIMIT %(k)s
    """

    with connection() as conn:
        rows = conn.execute(
            sql,
            {
                "vec": vec,
                "text": query_text,
                "k": top_k,
                "cand": candidate_k,
                "rrf": RRF_K,
                "doc_types": doc_types,
            },
        ).fetchall()
    return rows


def search(
    query_embedding: list[float],
    query_text: str,
    top_k: int | None = None,
    doc_types: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Retrieve chunks using whichever mode HYBRID_SEARCH_ENABLED selects."""
    if settings.HYBRID_SEARCH_ENABLED:
        return hybrid_search(
            query_embedding, query_text, top_k=top_k, doc_types=doc_types
        )
    return dense_search(query_embedding, top_k=top_k, doc_types=doc_types)


def corpus_stats() -> dict[str, Any]:
    with connection() as conn:
        row = conn.execute(
            """
            SELECT
                (SELECT count(*) FROM documents)                              AS document_count,
                (SELECT count(*) FROM document_chunks)                        AS chunk_count,
                (SELECT count(*) FROM document_chunks WHERE embedding IS NULL) AS unembedded_chunks
            """
        ).fetchone()
    return row or {"document_count": 0, "chunk_count": 0, "unembedded_chunks": 0}
