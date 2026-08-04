"""Streamlit chat UI for the internal knowledge base agent.

Talks to the FastAPI backend over REST only — no shared code, no shared database
access. That boundary is what makes the Streamlit-to-React swap a frontend-only
change later.
"""

from __future__ import annotations

import os
from typing import Any

import requests
import streamlit as st

BACKEND = os.getenv("BACKEND_API_URL", "http://backend:8000").rstrip("/")
REQUEST_TIMEOUT = 120

DOC_TYPE_LABELS = {
    "sop": "SOP",
    "policy": "Policy",
    "training_guide": "Training guide",
    "other": "Document",
}

st.set_page_config(page_title="Internal Knowledge Assistant", page_icon="📘", layout="centered")


# --------------------------------------------------------------------------- #
# Backend calls
# --------------------------------------------------------------------------- #

def api_get(path: str, **params: Any) -> Any:
    response = requests.get(f"{BACKEND}{path}", params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def api_post(path: str, payload: dict | None = None, **params: Any) -> Any:
    response = requests.post(
        f"{BACKEND}{path}", json=payload, params=params, timeout=REQUEST_TIMEOUT
    )
    response.raise_for_status()
    return response.json()


@st.cache_data(ttl=30)
def fetch_config() -> dict:
    return api_get("/api/config")


@st.cache_data(ttl=15)
def fetch_health() -> dict:
    return api_get("/api/health")


def fetch_sessions() -> list[dict]:
    try:
        return api_get("/api/sessions", limit=25)
    except requests.RequestException:
        return []


def fetch_messages(session_id: str) -> list[dict]:
    try:
        return api_get(f"/api/sessions/{session_id}/messages")
    except requests.RequestException:
        return []


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #

def init_state() -> None:
    st.session_state.setdefault("session_id", None)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("user_label", "")
    st.session_state.setdefault("show_debug", False)


def load_session(session_id: str) -> None:
    st.session_state.session_id = session_id
    st.session_state.messages = [
        {
            "role": m["role"],
            "content": m["content"],
            "citations": m.get("citations") or [],
            # History rows don't carry the answered/intent flags, so past assistant
            # turns render as ordinary answers.
            "answered": True,
            "intent": "knowledge_query",
            "latency_ms": m.get("latency_ms"),
        }
        for m in fetch_messages(session_id)
    ]


def start_new_session() -> None:
    st.session_state.session_id = None
    st.session_state.messages = []


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #

def render_citations(citations: list[dict]) -> None:
    if not citations:
        return

    label = f"Sources ({len(citations)})"
    with st.expander(label):
        for citation in citations:
            doc_label = DOC_TYPE_LABELS.get(citation.get("doc_type", ""), "Document")

            locator = [f"**[{citation['index']}] {citation['filename']}**", f"*{doc_label}*"]
            if citation.get("section"):
                locator.append(f"section: {citation['section']}")
            if citation.get("page_number"):
                locator.append(f"page {citation['page_number']}")

            st.markdown(" · ".join(locator))
            st.caption(f"relevance {citation.get('score', 0):.3f}")
            st.markdown(f"> {citation['excerpt']}")
            st.divider()


def render_message(message: dict) -> None:
    with st.chat_message(message["role"]):
        is_unanswered = not message.get("answered", True)
        intent = message.get("intent", "knowledge_query")

        if message["role"] == "assistant" and is_unanswered and intent == "knowledge_query":
            # Visually distinct so "not in the documents" is never read as
            # "the documents say there is no requirement".
            st.warning(message["content"], icon="⚠️")
        else:
            st.markdown(message["content"])

        render_citations(message.get("citations") or [])

        if st.session_state.show_debug and message["role"] == "assistant":
            meta = []
            if message.get("latency_ms") is not None:
                meta.append(f"{message['latency_ms']} ms")
            if message.get("retry_count"):
                meta.append(f"{message['retry_count']} retry/retries")
            if message.get("search_queries"):
                meta.append("searched: " + " | ".join(message["search_queries"]))
            if meta:
                st.caption(" · ".join(meta))


def render_sidebar(config: dict) -> None:
    with st.sidebar:
        st.subheader("Session")

        st.session_state.user_label = st.text_input(
            "Your name",
            value=st.session_state.user_label,
            placeholder="e.g. A. Sharma",
            help="Labels your chat sessions. This POC has no authentication.",
        )

        if st.button("New chat", use_container_width=True):
            start_new_session()
            st.rerun()

        sessions = fetch_sessions()
        if sessions:
            options = {
                f"{s.get('title') or 'Untitled'} ({s.get('message_count', 0)})": s["id"]
                for s in sessions
            }
            choice = st.selectbox(
                "Recent chats",
                options=["—"] + list(options.keys()),
                index=0,
            )
            if choice != "—" and options[choice] != st.session_state.session_id:
                load_session(options[choice])
                st.rerun()

        st.divider()
        st.subheader("Knowledge base")

        try:
            health = fetch_health()
            corpus = health.get("corpus", {})
            col1, col2 = st.columns(2)
            col1.metric("Documents", corpus.get("document_count", 0))
            col2.metric("Chunks", corpus.get("chunk_count", 0))

            if health.get("status") != "ok":
                st.error("Backend reports: degraded", icon="🚨")
            for warning in health.get("warnings", []):
                st.warning(warning, icon="⚠️")
        except requests.RequestException as exc:
            st.error(f"Cannot reach the backend at {BACKEND}\n\n{exc}", icon="🚨")

        with st.expander("Add a document"):
            upload = st.file_uploader(
                "PDF, DOCX, TXT or MD", type=["pdf", "docx", "txt", "md"]
            )
            doc_type = st.selectbox(
                "Category", ["sop", "policy", "training_guide", "other"], index=0
            )
            if upload is not None and st.button("Upload and index", use_container_width=True):
                with st.spinner("Uploading..."):
                    try:
                        requests.post(
                            f"{BACKEND}/api/documents/upload",
                            files={"file": (upload.name, upload.getvalue())},
                            data={"doc_type": doc_type},
                            timeout=REQUEST_TIMEOUT,
                        ).raise_for_status()
                    except requests.RequestException as exc:
                        st.error(f"Upload failed: {exc}")
                    else:
                        with st.spinner("Indexing (parsing, chunking, embedding)..."):
                            try:
                                result = api_post("/api/documents/ingest")
                                st.success(
                                    f"Indexed {result['documents_processed']} document(s), "
                                    f"{result['chunks_written']} chunk(s)."
                                )
                                for error in result.get("errors", []):
                                    st.warning(error)
                                fetch_health.clear()
                            except requests.RequestException as exc:
                                st.error(f"Indexing failed: {exc}")

        if st.button("Re-index all documents", use_container_width=True):
            with st.spinner("Re-indexing..."):
                try:
                    result = api_post("/api/documents/ingest")
                    st.success(
                        f"{result['documents_processed']} indexed, "
                        f"{result['documents_skipped']} unchanged."
                    )
                    fetch_health.clear()
                except requests.RequestException as exc:
                    st.error(f"Indexing failed: {exc}")

        st.divider()
        st.subheader("Configuration")
        st.caption(
            f"**Answering model**  \n`{config.get('llm_model', '?')}`  \n\n"
            f"**Agent steps**  \n`{config.get('llm_fast_model', '?')}`  \n\n"
            f"**Embeddings**  \n`{config.get('embedding_model', '?')}` "
            f"(dim {config.get('embedding_dim', '?')})  \n\n"
            f"**top_k** {config.get('retrieval_top_k')} · "
            f"**temp** {config.get('llm_temperature')} · "
            f"**grading** {'on' if config.get('relevance_grading_enabled') else 'off'} · "
            f"**hybrid** {'on' if config.get('hybrid_search_enabled') else 'off'}"
        )

        st.session_state.show_debug = st.toggle(
            "Show agent trace", value=st.session_state.show_debug
        )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    init_state()

    try:
        config = fetch_config()
    except requests.RequestException as exc:
        st.title("📘 Internal Knowledge Assistant")
        st.error(
            f"The backend at `{BACKEND}` is not reachable yet.\n\n"
            f"`{exc}`\n\n"
            "If you just started the stack, give it a few seconds and refresh. "
            "Otherwise check `docker compose logs backend`.",
            icon="🚨",
        )
        return

    company = config.get("company_name", "Company")
    st.title("📘 Internal Knowledge Assistant")
    st.caption(
        f"{company} — SOPs, policies and training guides. "
        "Every answer is drawn from indexed documents and cited."
    )

    render_sidebar(config)

    for message in st.session_state.messages:
        render_message(message)

    if not st.session_state.messages:
        st.info(
            "Ask a question about a company SOP, policy, or training guide.\n\n"
            "For example: *What PPE is required in the loading bay?* or "
            "*How do I report a damaged shipment?*",
            icon="💬",
        )

    prompt = st.chat_input("Ask about an SOP, policy, or training guide...")
    if not prompt:
        return

    st.session_state.messages.append({"role": "user", "content": prompt, "citations": []})
    render_message(st.session_state.messages[-1])

    with st.chat_message("assistant"):
        with st.spinner("Searching documents..."):
            try:
                result = api_post(
                    "/api/chat",
                    {
                        "message": prompt,
                        "session_id": st.session_state.session_id,
                        "user_label": st.session_state.user_label or None,
                        "include_trace": st.session_state.show_debug,
                    },
                )
            except requests.RequestException as exc:
                st.error(f"Request failed: {exc}", icon="🚨")
                st.session_state.messages.pop()
                return

    st.session_state.session_id = result["session_id"]
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": result["answer"],
            "citations": result.get("citations") or [],
            "answered": result.get("answered", True),
            "intent": result.get("intent", "knowledge_query"),
            "latency_ms": result.get("latency_ms"),
            "retry_count": result.get("retry_count", 0),
            "search_queries": result.get("search_queries", []),
        }
    )

    # Re-render so the new turn shows with citations and trace in one pass.
    st.rerun()


main()
