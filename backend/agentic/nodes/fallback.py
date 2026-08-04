"""Terminal paths that don't produce a document-grounded answer.

Kept explicit so the UI can render them differently from a real answer — an
employee must never mistake "the documents don't cover this" for "the SOP says
there is no requirement".
"""

from __future__ import annotations

import logging

from agentic.prompts import build_small_talk_prompt
from agentic.state import AgentState, trace_event
from config import settings
from llm_layer.router import LLMError, chat_completion

LOGGER = logging.getLogger(__name__)


async def direct_answer(state: AgentState) -> AgentState:
    """Greetings and questions about the assistant — no retrieval needed."""
    emit = state.get("emit")
    if emit:
        await emit({"type": "status", "node": "direct_answer", "label": "Replying"})

    if state.get("intent") == "out_of_scope":
        answer = (
            "I'm set up to help with our internal SOPs, policies, and training guides — "
            "I'm not able to help with that here."
        )
    else:
        try:
            answer = await chat_completion(
                build_small_talk_prompt(state["question"], state.get("history", [])),
                model=settings.fast_model,
                max_tokens=200,
            )
        except LLMError as exc:
            LOGGER.warning("Small-talk generation failed (%s); using static reply", exc)
            answer = (
                f"Hello — I'm the {settings.COMPANY_NAME} knowledge assistant. Ask me about "
                "our SOPs, policies, or training guides and I'll answer with sources."
            )

    if emit:
        await emit({"type": "token", "text": answer})

    return {
        "answer": answer,
        "citations": [],
        # Not a grounded document answer, so the UI shouldn't badge it as one.
        "answered": False,
        "trace": state.get("trace", [])
        + [trace_event("direct_answer", intent=state.get("intent"))],
    }


async def no_answer_fallback(state: AgentState) -> AgentState:
    """Retrieval and rewriting both came up empty — say so plainly."""
    emit = state.get("emit")
    if emit:
        await emit({"type": "status", "node": "no_answer_fallback", "label": "No match found"})

    attempts = state.get("rewrite_history", [])
    answer = (
        "I couldn't find this in our current documents. You may want to check with "
        f"{settings.FALLBACK_CONTACT} or search for the relevant SOP directly."
    )

    if emit:
        await emit({"type": "token", "text": answer})

    LOGGER.info("No-answer fallback after %d search attempt(s): %s", len(attempts), attempts)

    return {
        "answer": answer,
        "citations": [],
        "answered": False,
        "trace": state.get("trace", [])
        + [
            trace_event(
                "no_answer_fallback",
                attempts=attempts,
                retries=state.get("retry_count", 0),
            )
        ],
    }
