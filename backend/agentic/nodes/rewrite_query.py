"""Turn a conversational message into a standalone retrieval query.

Also the retry point: when grading rejects everything, control comes back here and
the node is told which queries already failed so it tries different wording.
"""

from __future__ import annotations

import logging

from agentic.prompts import build_rewrite_prompt
from agentic.state import AgentState, trace_event
from config import settings
from llm_layer.router import LLMError, chat_completion

LOGGER = logging.getLogger(__name__)

MAX_QUERY_CHARS = 400


async def rewrite_query(state: AgentState) -> AgentState:
    question = state["question"]
    attempts = state.get("rewrite_history", [])
    retry_count = state.get("retry_count", 0)

    emit = state.get("emit")
    if emit:
        label = "Rephrasing the search" if retry_count else "Building search query"
        await emit({"type": "status", "node": "rewrite_query", "label": label})

    search_query = question
    try:
        raw = await chat_completion(
            build_rewrite_prompt(question, state.get("history", []), attempts),
            model=settings.fast_model,
            temperature=0.0 if not retry_count else 0.4,
            max_tokens=128,
        )
        candidate = raw.strip().strip('"').strip()
        if candidate:
            search_query = candidate[:MAX_QUERY_CHARS]
    except LLMError as exc:
        # Fall back to the raw question rather than failing the request.
        LOGGER.warning("Query rewrite failed (%s); searching with the raw question", exc)

    return {
        "search_query": search_query,
        "rewrite_history": attempts + [search_query],
        "trace": state.get("trace", [])
        + [trace_event("rewrite_query", query=search_query, attempt=retry_count + 1)],
    }
