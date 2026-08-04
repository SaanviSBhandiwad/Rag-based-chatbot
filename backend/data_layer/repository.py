"""CRUD helpers over the schema in schema.py.

All functions here are synchronous; async callers wrap them in `run_db()` so the
event loop stays free.
"""

from __future__ import annotations

import logging
from typing import Any, Sequence

from psycopg.types.json import Jsonb

from data_layer.db import connection, to_vector_literal

LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #

def get_document_by_path(source_path: str) -> dict[str, Any] | None:
    with connection() as conn:
        return conn.execute(
            "SELECT id::text, filename, doc_type, source_path, checksum, chunk_count, "
            "       page_count, ingested_at, metadata "
            "FROM documents WHERE source_path = %s",
            (source_path,),
        ).fetchone()


def list_documents() -> list[dict[str, Any]]:
    with connection() as conn:
        return conn.execute(
            """
            SELECT d.id::text, d.filename, d.doc_type, d.source_path, d.checksum,
                   d.page_count, d.chunk_count, d.ingested_at, d.metadata,
                   count(c.id) AS actual_chunks
            FROM documents d
            LEFT JOIN document_chunks c ON c.document_id = d.id
            GROUP BY d.id
            ORDER BY d.doc_type, d.filename
            """
        ).fetchall()


def upsert_document(
    *,
    filename: str,
    doc_type: str,
    source_path: str,
    checksum: str,
    page_count: int | None = None,
    metadata: dict | None = None,
) -> str:
    """Insert or update a document row and return its id.

    On update, existing chunks are deleted — the caller is re-chunking the file,
    so stale chunks must not survive alongside the new ones.
    """
    with connection() as conn:
        row = conn.execute(
            """
            INSERT INTO documents (filename, doc_type, source_path, checksum, page_count, metadata)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (source_path) DO UPDATE SET
                filename    = EXCLUDED.filename,
                doc_type    = EXCLUDED.doc_type,
                checksum    = EXCLUDED.checksum,
                page_count  = EXCLUDED.page_count,
                metadata    = EXCLUDED.metadata,
                ingested_at = now()
            RETURNING id::text, (xmax <> 0) AS was_update
            """,
            (filename, doc_type, source_path, checksum, page_count, Jsonb(metadata or {})),
        ).fetchone()

        document_id = row["id"]
        if row["was_update"]:
            conn.execute("DELETE FROM document_chunks WHERE document_id = %s", (document_id,))

    return document_id


def delete_document(document_id: str) -> bool:
    with connection() as conn:
        cur = conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))
        return cur.rowcount > 0


def set_chunk_count(document_id: str, count: int) -> None:
    with connection() as conn:
        conn.execute(
            "UPDATE documents SET chunk_count = %s WHERE id = %s", (count, document_id)
        )


# --------------------------------------------------------------------------- #
# Chunks
# --------------------------------------------------------------------------- #

def insert_chunks(document_id: str, chunks: Sequence[dict[str, Any]]) -> int:
    """Bulk-insert chunks with their embeddings.

    Each chunk dict: content, chunk_index, embedding, token_count, page_number,
    section, metadata.
    """
    if not chunks:
        return 0

    rows = [
        (
            document_id,
            c["chunk_index"],
            c["content"],
            to_vector_literal(c["embedding"]),
            c.get("token_count"),
            c.get("page_number"),
            c.get("section"),
            Jsonb(c.get("metadata") or {}),
        )
        for c in chunks
    ]

    with connection() as conn, conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO document_chunks
                (document_id, chunk_index, content, embedding, token_count,
                 page_number, section, metadata)
            VALUES (%s, %s, %s, %s::vector, %s, %s, %s, %s)
            ON CONFLICT (document_id, chunk_index) DO UPDATE SET
                content     = EXCLUDED.content,
                embedding   = EXCLUDED.embedding,
                token_count = EXCLUDED.token_count,
                page_number = EXCLUDED.page_number,
                section     = EXCLUDED.section,
                metadata    = EXCLUDED.metadata
            """,
            rows,
        )

    return len(rows)


def get_chunk(chunk_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        return conn.execute(
            """
            SELECT c.id::text AS chunk_id, c.content, c.chunk_index, c.page_number,
                   c.section, c.metadata, d.filename, d.doc_type
            FROM document_chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.id = %s
            """,
            (chunk_id,),
        ).fetchone()


# --------------------------------------------------------------------------- #
# Chat sessions
# --------------------------------------------------------------------------- #

def create_session(user_label: str | None = None, title: str | None = None) -> dict[str, Any]:
    with connection() as conn:
        return conn.execute(
            "INSERT INTO chat_sessions (user_label, title) VALUES (%s, %s) "
            "RETURNING id::text, user_label, title, created_at",
            (user_label, title),
        ).fetchone()


def get_session(session_id: str) -> dict[str, Any] | None:
    with connection() as conn:
        return conn.execute(
            "SELECT id::text, user_label, title, created_at FROM chat_sessions WHERE id = %s",
            (session_id,),
        ).fetchone()


def list_sessions(limit: int = 50) -> list[dict[str, Any]]:
    with connection() as conn:
        return conn.execute(
            """
            SELECT s.id::text, s.user_label, s.title, s.created_at,
                   count(m.id) AS message_count,
                   max(m.created_at) AS last_message_at
            FROM chat_sessions s
            LEFT JOIN chat_messages m ON m.session_id = s.id
            GROUP BY s.id
            ORDER BY COALESCE(max(m.created_at), s.created_at) DESC
            LIMIT %s
            """,
            (limit,),
        ).fetchall()


def delete_session(session_id: str) -> bool:
    with connection() as conn:
        cur = conn.execute("DELETE FROM chat_sessions WHERE id = %s", (session_id,))
        return cur.rowcount > 0


def ensure_session_title(session_id: str, first_question: str) -> None:
    """Label an untitled session with its opening question, for the sidebar."""
    title = first_question.strip().replace("\n", " ")
    if len(title) > 60:
        title = title[:57] + "..."
    with connection() as conn:
        conn.execute(
            "UPDATE chat_sessions SET title = %s WHERE id = %s AND title IS NULL",
            (title, session_id),
        )


# --------------------------------------------------------------------------- #
# Chat messages
# --------------------------------------------------------------------------- #

def add_message(
    *,
    session_id: str,
    role: str,
    content: str,
    citations: list | None = None,
    trace: dict | None = None,
    latency_ms: int | None = None,
) -> dict[str, Any]:
    with connection() as conn:
        return conn.execute(
            """
            INSERT INTO chat_messages (session_id, role, content, citations, trace, latency_ms)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id::text, session_id::text, role, content, citations, trace,
                      latency_ms, created_at
            """,
            (
                session_id,
                role,
                content,
                Jsonb(citations or []),
                Jsonb(trace or {}),
                latency_ms,
            ),
        ).fetchone()


def get_messages(session_id: str, limit: int = 200) -> list[dict[str, Any]]:
    with connection() as conn:
        return conn.execute(
            """
            SELECT id::text, session_id::text, role, content, citations, trace,
                   latency_ms, created_at
            FROM chat_messages
            WHERE session_id = %s
            ORDER BY created_at ASC
            LIMIT %s
            """,
            (session_id, limit),
        ).fetchall()


def get_recent_turns(session_id: str, turns: int) -> list[dict[str, str]]:
    """Last N messages as role/content pairs, oldest first.

    Feeds the query-rewriting node so follow-ups like "what about returns?"
    resolve against what was already discussed.
    """
    if turns <= 0:
        return []

    with connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content
            FROM chat_messages
            WHERE session_id = %s
            ORDER BY created_at DESC
            LIMIT %s
            """,
            (session_id, turns),
        ).fetchall()

    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]
