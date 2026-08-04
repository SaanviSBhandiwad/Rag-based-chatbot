"""Chat session and history endpoints."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from api.schemas import MessageOut, SessionCreate, SessionOut
from data_layer import repository
from data_layer.db import run_db

router = APIRouter(prefix="/api/sessions", tags=["sessions"])


@router.get("", response_model=list[SessionOut])
async def list_sessions(limit: int = Query(default=50, ge=1, le=200)) -> list[SessionOut]:
    rows = await run_db(repository.list_sessions, limit)
    return [SessionOut(**row) for row in rows]


@router.post("", response_model=SessionOut, status_code=201)
async def create_session(payload: SessionCreate) -> SessionOut:
    row = await run_db(repository.create_session, payload.user_label, payload.title)
    return SessionOut(**row)


@router.get("/{session_id}", response_model=SessionOut)
async def get_session(session_id: str) -> SessionOut:
    row = await run_db(repository.get_session, session_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionOut(**row)


@router.delete("/{session_id}", status_code=204)
async def delete_session(session_id: str) -> None:
    deleted = await run_db(repository.delete_session, session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Session not found")


@router.get("/{session_id}/messages", response_model=list[MessageOut])
async def get_messages(
    session_id: str, limit: int = Query(default=200, ge=1, le=1000)
) -> list[MessageOut]:
    session = await run_db(repository.get_session, session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="Session not found")

    rows = await run_db(repository.get_messages, session_id, limit)
    return [
        MessageOut(
            id=row["id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            citations=row["citations"] or [],
            latency_ms=row["latency_ms"],
            created_at=row["created_at"],
        )
        for row in rows
    ]
