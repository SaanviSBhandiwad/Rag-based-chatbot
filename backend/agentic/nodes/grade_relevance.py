"""Self-grading step: does the retrieved evidence actually answer the question?

This is the difference between an agent and a vector search bolted to an LLM.
Similarity search always returns its top-k, however irrelevant — without this
check the generator gets handed loosely-related SOP text and is tempted to
improvise around it. Chunks that fail grading are dropped; if nothing survives,
the graph loops back to rewrite the query.
"""

from __future__ import annotations

import logging

from agentic.prompts import build_grading_prompt
from agentic.state import AgentState, trace_event
from config import settings
from llm_layer.router import LLMError, json_completion

LOGGER = logging.getLogger(__name__)


async def grade_relevance(state: AgentState) -> AgentState:
    chunks = state.get("chunks", [])

    if not chunks:
        return {
            "relevant_chunks": [],
            "trace": state.get("trace", []) + [trace_event("grade_relevance", skipped="no chunks")],
        }

    if not settings.RELEVANCE_GRADING_ENABLED:
        return {
            "relevant_chunks": chunks[: settings.RETRIEVAL_TOP_K],
            "trace": state.get("trace", []) + [trace_event("grade_relevance", skipped=True)],
        }

    emit = state.get("emit")
    if emit:
        await emit(
            {"type": "status", "node": "grade_relevance", "label": "Checking source relevance"}
        )

    question = state["question"]

    try:
        result = await json_completion(
            build_grading_prompt(question, chunks),
            model=settings.fast_model,
            default=None,
            max_tokens=1024,
        )
    except LLMError as exc:
        # If the grader is unavailable, pass the retrieved chunks through rather than
        # refusing to answer. The generator's own grounding rules still apply.
        LOGGER.warning("Relevance grading failed (%s); passing chunks through ungraded", exc)
        return {
            "relevant_chunks": chunks[: settings.RETRIEVAL_TOP_K],
            "trace": state.get("trace", [])
            + [trace_event("grade_relevance", error=str(exc), degraded=True)],
        }

    gradings = (result or {}).get("gradings")
    if not isinstance(gradings, list) or not gradings:
        LOGGER.warning("Unparseable grading response; passing chunks through ungraded")
        return {
            "relevant_chunks": chunks[: settings.RETRIEVAL_TOP_K],
            "trace": state.get("trace", [])
            + [trace_event("grade_relevance", error="unparseable response", degraded=True)],
        }

    relevant_indices: set[int] = set()
    reasons: list[dict] = []
    for entry in gradings:
        if not isinstance(entry, dict):
            continue
        try:
            idx = int(entry.get("index"))
        except (TypeError, ValueError):
            continue
        if not 1 <= idx <= len(chunks):
            continue
        is_relevant = bool(entry.get("relevant"))
        if is_relevant:
            relevant_indices.add(idx)
        reasons.append(
            {
                "index": idx,
                "relevant": is_relevant,
                "filename": chunks[idx - 1].get("filename"),
                "reason": str(entry.get("reason", ""))[:200],
            }
        )

    # Preserve retrieval order (best-scoring first) among the survivors.
    relevant = [c for i, c in enumerate(chunks, start=1) if i in relevant_indices]
    relevant = relevant[: settings.RETRIEVAL_TOP_K]

    LOGGER.info("Grading kept %d of %d chunk(s)", len(relevant), len(chunks))

    if emit:
        await emit(
            {
                "type": "status",
                "node": "grade_relevance",
                "label": f"{len(relevant)} of {len(chunks)} passage(s) judged relevant",
            }
        )

    return {
        "relevant_chunks": relevant,
        "trace": state.get("trace", [])
        + [
            trace_event(
                "grade_relevance",
                graded=len(chunks),
                kept=len(relevant),
                verdicts=reasons,
            )
        ],
    }
