"""Embed the search query and pull candidate chunks from pgvector."""

from __future__ import annotations

import logging

from agentic.state import AgentState, trace_event
from config import settings
from data_layer import vector_search
from data_layer.db import run_db
from llm_layer.embeddings import EmbeddingError, embed_query

LOGGER = logging.getLogger(__name__)


async def retrieve(state: AgentState) -> AgentState:
    query = state.get("search_query") or state["question"]

    emit = state.get("emit")
    if emit:
        await emit({"type": "status", "node": "retrieve", "label": "Searching documents"})

    try:
        query_vector = await embed_query(query)
    except EmbeddingError as exc:
        LOGGER.error("Query embedding failed: %s", exc)
        return {
            "chunks": [],
            "trace": state.get("trace", [])
            + [trace_event("retrieve", error=str(exc), retrieved=0)],
        }

    # Grading filters the candidate set down, so retrieve more than top_k when it is
    # enabled and let the grader do the narrowing.
    fetch_k = (
        max(settings.RETRIEVAL_TOP_K * 2, settings.RETRIEVAL_TOP_K)
        if settings.RELEVANCE_GRADING_ENABLED
        else settings.RETRIEVAL_TOP_K
    )

    chunks = await run_db(
        vector_search.search,
        query_vector,
        query,
        fetch_k,
    )

    # Drop obvious noise before it reaches the grader (saves tokens on a corpus that
    # simply doesn't cover the topic).
    threshold = settings.SIMILARITY_THRESHOLD
    kept = [
        c
        for c in chunks
        if c.get("vector_score") is None or float(c["vector_score"]) >= threshold
    ]

    if emit:
        await emit(
            {
                "type": "status",
                "node": "retrieve",
                "label": f"Found {len(kept)} candidate passage(s)",
            }
        )

    LOGGER.info(
        "Retrieved %d chunk(s) (%d above similarity %.2f) for query: %s",
        len(chunks),
        len(kept),
        threshold,
        query,
    )

    return {
        "chunks": kept,
        "trace": state.get("trace", [])
        + [
            trace_event(
                "retrieve",
                query=query,
                mode="hybrid" if settings.HYBRID_SEARCH_ENABLED else "dense",
                retrieved=len(chunks),
                above_threshold=len(kept),
                top_score=round(float(chunks[0]["score"]), 4) if chunks else None,
            )
        ],
    }
