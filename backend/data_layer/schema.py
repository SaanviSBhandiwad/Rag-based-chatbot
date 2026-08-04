"""Idempotent schema management.

The embedding column's dimension comes from EMBEDDING_DIM, so the DDL cannot live
in a static .sql file — it is applied here at startup by both the backend and the
ingestion worker. Running this repeatedly is safe.
"""

from __future__ import annotations

import logging

from config import settings
from data_layer.db import connection

LOGGER = logging.getLogger(__name__)

# pgvector's HNSW and IVFFlat index types cap out at 2000 dimensions. Above that we
# fall back to exact search, which is fine at POC corpus sizes.
ANN_INDEX_MAX_DIM = 2000


class EmbeddingDimensionMismatch(RuntimeError):
    """Raised when the stored vector column disagrees with EMBEDDING_DIM."""


def _existing_embedding_dim(conn) -> int | None:
    """Dimension of document_chunks.embedding, or None if the table is absent.

    pgvector encodes the declared dimension in the column's atttypmod.
    """
    row = conn.execute(
        """
        SELECT a.atttypmod AS dim
        FROM pg_attribute a
        JOIN pg_class c ON c.oid = a.attrelid
        JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE c.relname = 'document_chunks'
          AND a.attname = 'embedding'
          AND n.nspname = current_schema()
          AND a.attnum > 0
          AND NOT a.attisdropped
        """
    ).fetchone()
    if row is None:
        return None
    dim = row["dim"]
    return dim if isinstance(dim, int) and dim > 0 else None


def ensure_schema() -> None:
    dim = settings.EMBEDDING_DIM

    with connection() as conn:
        # The compose init script creates these, but the ingestion worker may reach a
        # database that was provisioned some other way.
        conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")
        conn.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")

        current = _existing_embedding_dim(conn)
        if current is not None and current != dim:
            raise EmbeddingDimensionMismatch(
                f"document_chunks.embedding is vector({current}) but EMBEDDING_DIM={dim}.\n"
                "Embeddings from different models are not interchangeable, so changing the "
                "embedding model requires re-indexing the corpus. Either:\n"
                f"  - set EMBEDDING_DIM back to {current} in .env, or\n"
                "  - wipe and re-ingest:  docker compose --profile ingest run --rm ingest --reset"
            )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                filename     TEXT NOT NULL,
                doc_type     TEXT NOT NULL,
                source_path  TEXT NOT NULL UNIQUE,
                checksum     TEXT NOT NULL,
                page_count   INT,
                chunk_count  INT NOT NULL DEFAULT 0,
                ingested_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                metadata     JSONB NOT NULL DEFAULT '{}'::jsonb
            )
            """
        )

        conn.execute(
            f"""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index INT NOT NULL,
                content     TEXT NOT NULL,
                embedding   VECTOR({dim}),
                token_count INT,
                page_number INT,
                section     TEXT,
                metadata    JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
                content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
                UNIQUE (document_id, chunk_index)
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_sessions (
                id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                user_label TEXT,
                title      TEXT,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_messages (
                id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                session_id    UUID NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE,
                role          TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content       TEXT NOT NULL,
                citations     JSONB NOT NULL DEFAULT '[]'::jsonb,
                trace         JSONB NOT NULL DEFAULT '{}'::jsonb,
                latency_ms    INT,
                created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
            )
            """
        )

        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_document ON document_chunks (document_id)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_chunks_tsv ON document_chunks USING gin (content_tsv)"
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_session "
            "ON chat_messages (session_id, created_at)"
        )

        if dim <= ANN_INDEX_MAX_DIM:
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw "
                "ON document_chunks USING hnsw (embedding vector_cosine_ops)"
            )
        else:
            LOGGER.warning(
                "EMBEDDING_DIM=%d exceeds pgvector's %d-dimension ANN index limit; "
                "falling back to exact search (fine for POC corpus sizes).",
                dim,
                ANN_INDEX_MAX_DIM,
            )

    LOGGER.info("Schema ready (embedding dimension %d).", dim)


def reset_corpus() -> None:
    """Drop all ingested documents and chunks. Chat history is preserved."""
    with connection() as conn:
        conn.execute("DROP TABLE IF EXISTS document_chunks CASCADE")
        conn.execute("DROP TABLE IF EXISTS documents CASCADE")
    LOGGER.warning("Corpus tables dropped.")
    ensure_schema()
