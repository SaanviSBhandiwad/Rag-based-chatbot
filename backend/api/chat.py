"""Chat endpoints: one request/response POST and one streaming WebSocket."""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect

from agentic.graph import run_agent
from api.schemas import ChatRequest, ChatResponse
from config import settings
from data_layer import repository
from data_layer.db import run_db

LOGGER = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["chat"])


async def _resolve_session(session_id: str | None, user_label: str | None) -> str:
    """Return an existing session id, or create one."""
    if session_id:
        session = await run_db(repository.get_session, session_id)
        if session is None:
            raise HTTPException(status_code=404, detail=f"Unknown session_id: {session_id}")
        return session_id

    created = await run_db(repository.create_session, user_label, None)
    return created["id"]


async def _persist_turn(
    session_id: str,
    question: str,
    result: dict[str, Any],
) -> dict[str, Any]:
    await run_db(repository.ensure_session_title, session_id, question)
    return await run_db(
        repository.add_message,
        session_id=session_id,
        role="assistant",
        content=result["answer"],
        citations=result["citations"],
        trace={
            "intent": result["intent"],
            "search_queries": result["search_queries"],
            "retry_count": result["retry_count"],
            "answered": result["answered"],
            "events": result["trace"],
        },
        latency_ms=result["latency_ms"],
    )


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    session_id = await _resolve_session(request.session_id, request.user_label)

    history = await run_db(
        repository.get_recent_turns, session_id, settings.CONVERSATION_HISTORY_TURNS
    )

    await run_db(
        repository.add_message,
        session_id=session_id,
        role="user",
        content=request.message,
    )

    try:
        result = await run_agent(
            request.message, session_id=session_id, history=history
        )
    except Exception as exc:  # noqa: BLE001 - convert any agent failure into a 502
        LOGGER.exception("Agent run failed")
        raise HTTPException(status_code=502, detail=f"Agent execution failed: {exc}") from exc

    stored = await _persist_turn(session_id, request.message, result)

    return ChatResponse(
        session_id=session_id,
        message_id=stored["id"],
        answer=result["answer"],
        citations=result["citations"],
        answered=result["answered"],
        intent=result["intent"],
        model=result["model"],
        latency_ms=result["latency_ms"],
        retry_count=result["retry_count"],
        search_queries=result["search_queries"],
        trace=result["trace"] if request.include_trace else None,
    )


@router.websocket("/chat/stream")
async def chat_stream(websocket: WebSocket) -> None:
    """Streamed chat.

    Client sends: {"message": "...", "session_id": "...", "user_label": "..."}
    Server sends a sequence of events:
        {"type": "session",   "session_id": "..."}
        {"type": "status",    "node": "retrieve", "label": "Searching documents"}
        {"type": "token",     "text": "..."}
        {"type": "citations", "citations": [...]}
        {"type": "done",      ...summary fields...}
        {"type": "error",     "detail": "..."}
    """
    await websocket.accept()

    try:
        while True:
            payload = await websocket.receive_json()

            message = (payload or {}).get("message", "").strip()
            if not message:
                await websocket.send_json({"type": "error", "detail": "Empty message."})
                continue

            try:
                session_id = await _resolve_session(
                    payload.get("session_id"), payload.get("user_label")
                )
            except HTTPException as exc:
                await websocket.send_json({"type": "error", "detail": exc.detail})
                continue

            await websocket.send_json({"type": "session", "session_id": session_id})

            history = await run_db(
                repository.get_recent_turns, session_id, settings.CONVERSATION_HISTORY_TURNS
            )
            await run_db(
                repository.add_message,
                session_id=session_id,
                role="user",
                content=message,
            )

            async def emit(event: dict[str, Any]) -> None:
                await websocket.send_json(event)

            try:
                result = await run_agent(
                    message, session_id=session_id, history=history, emit=emit
                )
            except Exception as exc:  # noqa: BLE001
                LOGGER.exception("Streaming agent run failed")
                await websocket.send_json({"type": "error", "detail": str(exc)})
                continue

            stored = await _persist_turn(session_id, message, result)

            await websocket.send_json(
                {
                    "type": "done",
                    "session_id": session_id,
                    "message_id": stored["id"],
                    "answer": result["answer"],
                    "citations": result["citations"],
                    "answered": result["answered"],
                    "intent": result["intent"],
                    "model": result["model"],
                    "latency_ms": result["latency_ms"],
                    "retry_count": result["retry_count"],
                }
            )

    except WebSocketDisconnect:
        LOGGER.debug("Chat WebSocket disconnected.")
