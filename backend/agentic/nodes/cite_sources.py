"""Attach source citations to the generated answer.

An SOP assistant is only useful if an employee can verify what it told them, so
every answer carries the documents and the exact excerpts it was built from.

If the model used [n] markers we keep only the sources it actually cited, in the
order cited. If it ignored the convention, we fall back to listing every chunk
that was in front of it — better to over-disclose the evidence than to show none.
"""

from __future__ import annotations

import logging
import re

from agentic.state import AgentState, Citation, trace_event

LOGGER = logging.getLogger(__name__)

EXCERPT_CHARS = 600
_MARKER_RE = re.compile(r"\[(\d{1,2})\]")


def _excerpt(content: str) -> str:
    text = " ".join(content.split())
    if len(text) <= EXCERPT_CHARS:
        return text
    return text[:EXCERPT_CHARS].rsplit(" ", 1)[0] + "..."


def _to_citation(index: int, chunk: dict) -> Citation:
    return Citation(
        index=index,
        chunk_id=str(chunk.get("chunk_id", "")),
        document_id=str(chunk.get("document_id", "")),
        filename=chunk.get("filename", "unknown document"),
        doc_type=chunk.get("doc_type", "other"),
        page_number=chunk.get("page_number"),
        section=chunk.get("section"),
        excerpt=_excerpt(chunk.get("content", "")),
        score=round(float(chunk.get("score") or 0.0), 4),
    )


async def cite_sources(state: AgentState) -> AgentState:
    chunks = state.get("relevant_chunks", [])
    answer = state.get("answer", "")

    if not chunks:
        return {"citations": [], "trace": state.get("trace", [])}

    cited_order: list[int] = []
    for match in _MARKER_RE.finditer(answer):
        n = int(match.group(1))
        if 1 <= n <= len(chunks) and n not in cited_order:
            cited_order.append(n)

    if cited_order:
        citations = [_to_citation(n, chunks[n - 1]) for n in cited_order]
        mode = "cited"
    else:
        LOGGER.info("Answer contained no [n] markers; listing all retrieved sources.")
        citations = [_to_citation(i, c) for i, c in enumerate(chunks, start=1)]
        mode = "all_retrieved"

    emit = state.get("emit")
    if emit:
        await emit({"type": "citations", "citations": citations})

    return {
        "citations": citations,
        "trace": state.get("trace", [])
        + [trace_event("cite_sources", mode=mode, count=len(citations))],
    }
