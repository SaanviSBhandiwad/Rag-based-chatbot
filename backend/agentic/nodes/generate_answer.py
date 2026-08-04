"""Generate the grounded answer from graded-relevant chunks.

Uses the main (higher-quality) model and the editable system prompt in
config/system_prompt.md. When the caller supplies an `emit` callback the answer is
streamed token-by-token to the WebSocket client as it is produced.
"""

from __future__ import annotations

import logging

from agentic.prompts import build_answer_prompt
from agentic.state import AgentState, trace_event
from config import settings
from llm_layer.router import LLMError, chat_completion, stream_completion

LOGGER = logging.getLogger(__name__)


async def generate_answer(state: AgentState) -> AgentState:
    chunks = state.get("relevant_chunks", [])
    question = state["question"]
    history = state.get("history", [])
    emit = state.get("emit")

    messages = build_answer_prompt(question, chunks, history)

    if emit:
        await emit({"type": "status", "node": "generate_answer", "label": "Writing answer"})

    try:
        if emit:
            pieces: list[str] = []
            async for piece in stream_completion(messages, model=settings.LLM_MODEL):
                pieces.append(piece)
                await emit({"type": "token", "text": piece})
            answer = "".join(pieces).strip()
        else:
            answer = await chat_completion(messages, model=settings.LLM_MODEL)
    except LLMError as exc:
        LOGGER.error("Answer generation failed: %s", exc)
        return {
            "answer": (
                "I hit an error reaching the language model, so I can't answer right now. "
                f"Please try again in a moment, or contact {settings.FALLBACK_CONTACT} if it persists."
            ),
            "answered": False,
            "citations": [],
            "trace": state.get("trace", [])
            + [trace_event("generate_answer", error=str(exc))],
        }

    if not answer:
        return {
            "answer": (
                "I couldn't produce an answer from the documents I found. You may want to "
                f"check with {settings.FALLBACK_CONTACT}."
            ),
            "answered": False,
            "trace": state.get("trace", [])
            + [trace_event("generate_answer", error="empty response")],
        }

    return {
        "answer": answer,
        "answered": True,
        "trace": state.get("trace", [])
        + [
            trace_event(
                "generate_answer",
                model=settings.LLM_MODEL,
                chunks_used=len(chunks),
                answer_chars=len(answer),
            )
        ],
    }
