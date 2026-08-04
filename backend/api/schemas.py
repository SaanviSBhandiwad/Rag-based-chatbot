"""Request/response models. These drive the auto-generated OpenAPI docs at /docs."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class CitationOut(BaseModel):
    index: int
    chunk_id: str
    document_id: str
    filename: str
    doc_type: str
    page_number: int | None = None
    section: str | None = None
    excerpt: str
    score: float


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: str | None = Field(
        default=None, description="Omit to start a new session; the id is returned in the response."
    )
    user_label: str | None = Field(
        default=None, max_length=120, description="Free-text employee name (POC only, no auth)."
    )
    include_trace: bool = Field(
        default=False, description="Include the node-by-node execution trace in the response."
    )


class ChatResponse(BaseModel):
    session_id: str
    message_id: str
    answer: str
    citations: list[CitationOut] = []
    # False for greetings, out-of-scope replies, and the no-answer fallback — the UI
    # renders those distinctly so they are never mistaken for a grounded answer.
    answered: bool
    intent: str
    model: str
    latency_ms: int
    retry_count: int = 0
    search_queries: list[str] = []
    trace: list[dict[str, Any]] | None = None


class SessionOut(BaseModel):
    id: str
    user_label: str | None = None
    title: str | None = None
    created_at: datetime
    message_count: int | None = None
    last_message_at: datetime | None = None


class SessionCreate(BaseModel):
    user_label: str | None = Field(default=None, max_length=120)
    title: str | None = Field(default=None, max_length=200)


class MessageOut(BaseModel):
    id: str
    session_id: str
    role: str
    content: str
    citations: list[CitationOut] = []
    latency_ms: int | None = None
    created_at: datetime


class DocumentOut(BaseModel):
    id: str
    filename: str
    doc_type: str
    source_path: str
    page_count: int | None = None
    chunk_count: int
    actual_chunks: int | None = None
    ingested_at: datetime
    metadata: dict[str, Any] = {}


class IngestResponse(BaseModel):
    status: str
    documents_processed: int
    documents_skipped: int
    chunks_written: int
    errors: list[str] = []


class ComponentHealth(BaseModel):
    ok: bool
    detail: str | None = None
    info: dict[str, Any] = {}


class HealthResponse(BaseModel):
    status: str
    database: ComponentHealth
    llm: ComponentHealth
    embeddings: ComponentHealth
    corpus: dict[str, Any] = {}
    warnings: list[str] = []
