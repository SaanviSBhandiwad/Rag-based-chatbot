"""Route the message before spending a retrieval round on it.

"Hi" should not trigger a vector search, and "write me a python script" should be
declined rather than answered from SOPs. Uses the cheap fast model.
"""

from __future__ import annotations

import logging

from agentic.prompts import build_intent_prompt
from agentic.state import AgentState, trace_event
from config import settings
from llm_layer.router import LLMError, json_completion

LOGGER = logging.getLogger(__name__)

_VALID = {"knowledge_query", "small_talk", "out_of_scope"}


async def classify_intent(state: AgentState) -> AgentState:
    question = state["question"]

    if not settings.INTENT_CLASSIFICATION_ENABLED:
        return {
            "intent": "knowledge_query",
            "trace": state.get("trace", []) + [trace_event("classify_intent", skipped=True)],
        }

    emit = state.get("emit")
    if emit:
        await emit({"type": "status", "node": "classify_intent", "label": "Understanding question"})

    intent = "knowledge_query"
    try:
        result = await json_completion(
            build_intent_prompt(question, state.get("history", [])),
            model=settings.fast_model,
            default={},
            max_tokens=64,
        )
        candidate = (result or {}).get("intent")
        if candidate in _VALID:
            intent = candidate
        else:
            LOGGER.warning("Intent classifier returned %r; defaulting to knowledge_query", candidate)
    except LLMError as exc:
        # Never let the router step break the request — retrieval is the safe default.
        LOGGER.warning("Intent classification failed (%s); defaulting to knowledge_query", exc)

    return {
        "intent": intent,
        "trace": state.get("trace", []) + [trace_event("classify_intent", intent=intent)],
    }
