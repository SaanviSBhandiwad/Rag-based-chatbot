"""LangGraph wiring for the retrieval agent.

    classify_intent ─┬─> small talk / out of scope ─> direct_answer ─> END
                     │
                     └─> rewrite_query ─> retrieve ─> grade_relevance ─┐
                             ▲                                         │
                             │  relevant chunks? ──────── yes ─────────┤
                             │                                         │
                             └── bump_retry <── no, retries left ──────┤
                                                                       │
                                    no, retries exhausted ─────────────┤
                                                                       │
                     generate_answer ─> cite_sources ─> END  <─────────┘
                     no_answer_fallback ─> END

The loop back through rewrite_query is what makes this an agent: a failed
retrieval is a signal to rephrase and try again, not a reason to answer badly.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

from agentic.nodes.cite_sources import cite_sources
from agentic.nodes.classify_intent import classify_intent
from agentic.nodes.fallback import direct_answer, no_answer_fallback
from agentic.nodes.generate_answer import generate_answer
from agentic.nodes.grade_relevance import grade_relevance
from agentic.nodes.retrieve import retrieve
from agentic.nodes.rewrite_query import rewrite_query
from agentic.state import AgentState, EmitFn, new_state, trace_event
from config import settings

LOGGER = logging.getLogger(__name__)

_compiled: Any = None


async def bump_retry(state: AgentState) -> AgentState:
    """Count a failed retrieval round before looping back to rewrite the query."""
    count = state.get("retry_count", 0) + 1
    return {
        "retry_count": count,
        "trace": state.get("trace", []) + [trace_event("bump_retry", retry_count=count)],
    }


def route_after_intent(state: AgentState) -> Literal["retrieve_path", "direct"]:
    if state.get("intent") in {"small_talk", "out_of_scope"}:
        return "direct"
    return "retrieve_path"


def route_after_grading(state: AgentState) -> Literal["generate", "retry", "fallback"]:
    if state.get("relevant_chunks"):
        return "generate"
    if state.get("retry_count", 0) < settings.MAX_RETRIEVAL_RETRIES:
        return "retry"
    return "fallback"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("classify_intent", classify_intent)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("grade_relevance", grade_relevance)
    graph.add_node("bump_retry", bump_retry)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("cite_sources", cite_sources)
    graph.add_node("direct_answer", direct_answer)
    graph.add_node("no_answer_fallback", no_answer_fallback)

    graph.add_edge(START, "classify_intent")

    graph.add_conditional_edges(
        "classify_intent",
        route_after_intent,
        {"retrieve_path": "rewrite_query", "direct": "direct_answer"},
    )

    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("retrieve", "grade_relevance")

    graph.add_conditional_edges(
        "grade_relevance",
        route_after_grading,
        {
            "generate": "generate_answer",
            "retry": "bump_retry",
            "fallback": "no_answer_fallback",
        },
    )

    graph.add_edge("bump_retry", "rewrite_query")
    graph.add_edge("generate_answer", "cite_sources")
    graph.add_edge("cite_sources", END)
    graph.add_edge("direct_answer", END)
    graph.add_edge("no_answer_fallback", END)

    return graph.compile()


def get_graph():
    global _compiled
    if _compiled is None:
        _compiled = build_graph()
        LOGGER.info("Agent graph compiled.")
    return _compiled


async def run_agent(
    question: str,
    *,
    session_id: str | None = None,
    history: list[dict[str, str]] | None = None,
    emit: EmitFn | None = None,
) -> dict[str, Any]:
    """Execute the graph for one question and return the result payload."""
    started = time.perf_counter()

    initial = new_state(question, session_id=session_id, history=history, emit=emit)

    # Each retry adds a rewrite -> retrieve -> grade -> bump cycle; give the graph
    # headroom for the configured retries plus the terminal nodes.
    recursion_limit = 10 + settings.MAX_RETRIEVAL_RETRIES * 4

    final = await get_graph().ainvoke(initial, config={"recursion_limit": recursion_limit})

    latency_ms = int((time.perf_counter() - started) * 1000)

    return {
        "answer": final.get("answer", ""),
        "citations": final.get("citations", []),
        "answered": bool(final.get("answered")),
        "intent": final.get("intent", "knowledge_query"),
        "search_queries": final.get("rewrite_history", []),
        "retry_count": final.get("retry_count", 0),
        "trace": final.get("trace", []),
        "latency_ms": latency_ms,
        "model": settings.LLM_MODEL,
    }
