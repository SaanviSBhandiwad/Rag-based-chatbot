"""Shared state passed between LangGraph nodes."""

from __future__ import annotations

from typing import Any, Awaitable, Callable, Literal, TypedDict

Intent = Literal["knowledge_query", "small_talk", "out_of_scope"]

# Async callback nodes use to push progress/token events to a WebSocket client.
EmitFn = Callable[[dict[str, Any]], Awaitable[None]]


class Citation(TypedDict):
    """One source shown under an answer."""

    index: int  # the [n] marker used in the answer text
    chunk_id: str
    document_id: str
    filename: str
    doc_type: str
    page_number: int | None
    section: str | None
    excerpt: str
    score: float


class AgentState(TypedDict, total=False):
    # --- input ---
    question: str
    session_id: str | None
    history: list[dict[str, str]]

    # --- working values ---
    intent: Intent
    search_query: str
    rewrite_history: list[str]
    chunks: list[dict[str, Any]]
    relevant_chunks: list[dict[str, Any]]
    retry_count: int

    # --- output ---
    answer: str
    citations: list[Citation]
    answered: bool  # False when the fallback path produced the response
    trace: list[dict[str, Any]]

    # --- plumbing ---
    emit: EmitFn | None


def new_state(
    question: str,
    session_id: str | None = None,
    history: list[dict[str, str]] | None = None,
    emit: EmitFn | None = None,
) -> AgentState:
    return AgentState(
        question=question,
        session_id=session_id,
        history=history or [],
        intent="knowledge_query",
        search_query=question,
        rewrite_history=[],
        chunks=[],
        relevant_chunks=[],
        retry_count=0,
        answer="",
        citations=[],
        answered=False,
        trace=[],
        emit=emit,
    )


def trace_event(node: str, **details: Any) -> dict[str, Any]:
    """One entry in the state's execution trace.

    Surfaced in the UI's debug panel and stored on the message row, so a reviewer
    can see which path a given answer took (retries, grading verdicts, etc.).
    """
    return {"node": node, **details}
