"""Prompt construction for every node.

The answer-generation prompt lives in `config/system_prompt.md` (mounted into the
container) and is re-read whenever the file changes, so it can be tuned during a
demo without a rebuild or restart. The small internal prompts — intent, rewrite,
grading — stay in code because they are part of the control flow, not policy.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from config import settings

LOGGER = logging.getLogger(__name__)

_FALLBACK_TEMPLATE = """You are the Internal Knowledge Assistant for {{COMPANY_NAME}}.
Answer only from the retrieved context below. If the answer is not there, say:
"I couldn't find this in our current documents. You may want to check with
{{FALLBACK_CONTACT}} or search for the relevant SOP directly."
Cite sources inline using their bracket numbers.

## Retrieved context for this question:
{{RETRIEVED_CHUNKS}}

## Conversation history:
{{CONVERSATION_HISTORY}}

## Employee's question:
{{USER_QUESTION}}
"""

_cache: dict[str, Any] = {"mtime": None, "text": None}


def load_system_prompt_template() -> str:
    path = Path(settings.SYSTEM_PROMPT_PATH)

    try:
        mtime = path.stat().st_mtime
    except OSError:
        if _cache["text"] is None:
            LOGGER.warning(
                "System prompt not found at %s; using the built-in fallback template.", path
            )
            _cache["text"] = _FALLBACK_TEMPLATE
        return _cache["text"]

    if _cache["mtime"] != mtime:
        _cache["text"] = path.read_text(encoding="utf-8")
        _cache["mtime"] = mtime
        LOGGER.info("Loaded system prompt from %s", path)

    return _cache["text"]


def format_chunks(chunks: list[dict[str, Any]]) -> str:
    """Render retrieved chunks as numbered, attributed blocks.

    The [n] markers are what the model cites, and they line up with the citation
    list the UI renders, so a reader can always trace a claim back to a source.
    """
    if not chunks:
        return "(no documents were retrieved for this question)"

    blocks: list[str] = []
    for i, chunk in enumerate(chunks, start=1):
        locator_parts = [chunk.get("filename", "unknown document")]
        if chunk.get("section"):
            locator_parts.append(f"section: {chunk['section']}")
        if chunk.get("page_number"):
            locator_parts.append(f"page {chunk['page_number']}")
        locator = " — ".join(str(p) for p in locator_parts)

        blocks.append(f"[{i}] {locator}\n{chunk['content'].strip()}")

    return "\n\n---\n\n".join(blocks)


def format_history(history: list[dict[str, str]]) -> str:
    if not history:
        return "(this is the first message in the conversation)"
    lines = []
    for msg in history:
        speaker = "Employee" if msg.get("role") == "user" else "Assistant"
        lines.append(f"{speaker}: {msg.get('content', '').strip()}")
    return "\n".join(lines)


def build_answer_prompt(
    question: str,
    chunks: list[dict[str, Any]],
    history: list[dict[str, str]],
) -> list[dict[str, str]]:
    template = load_system_prompt_template()

    rendered = (
        template.replace("{{COMPANY_NAME}}", settings.COMPANY_NAME)
        .replace("{{FALLBACK_CONTACT}}", settings.FALLBACK_CONTACT)
        .replace("{{RETRIEVED_CHUNKS}}", format_chunks(chunks))
        .replace("{{CONVERSATION_HISTORY}}", format_history(history))
        .replace("{{USER_QUESTION}}", question.strip())
    )

    # Sent as a single user turn: Gemini, OpenAI and Anthropic all handle a fully
    # rendered instruction block this way, which keeps the router provider-agnostic.
    return [{"role": "user", "content": rendered}]


# --------------------------------------------------------------------------- #
# Internal control-flow prompts
# --------------------------------------------------------------------------- #

def build_intent_prompt(question: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": f"""Classify the employee's message for an internal knowledge-base assistant at {settings.COMPANY_NAME}, a logistics company. The assistant answers questions about company SOPs, policies, and training guides.

Categories:
- "knowledge_query": anything that might be answerable from company SOPs, policies, safety procedures, HR policy, or training material. Includes vague follow-ups that depend on earlier context.
- "small_talk": greetings, thanks, goodbyes, or questions about the assistant itself.
- "out_of_scope": clearly unrelated to company documents (general trivia, coding help, personal advice, current events).

Bias toward "knowledge_query" when uncertain — missing a real question is worse than running an unnecessary search.

Conversation so far:
{format_history(history)}

Message to classify:
{question.strip()}

Respond with JSON only: {{"intent": "knowledge_query" | "small_talk" | "out_of_scope"}}""",
        }
    ]


def build_rewrite_prompt(
    question: str,
    history: list[dict[str, str]],
    previous_attempts: list[str],
) -> list[dict[str, str]]:
    retry_note = ""
    if previous_attempts:
        attempts = "\n".join(f"- {a}" for a in previous_attempts)
        retry_note = f"""
These earlier search queries returned nothing relevant, so do NOT repeat them. Try different terminology — synonyms, the formal SOP name for the concept, or broader wording:
{attempts}
"""

    return [
        {
            "role": "user",
            "content": f"""Rewrite the employee's message into a standalone search query for retrieving passages from company SOPs, policy manuals, and training guides.

Rules:
- Resolve pronouns and follow-ups using the conversation history ("what about returns?" -> "returns policy for damaged shipments").
- Keep domain terms, form codes, and numbers exactly as written.
- Output the search query text only — no quotes, no explanation.
{retry_note}
Conversation so far:
{format_history(history)}

Employee's message:
{question.strip()}""",
        }
    ]


def build_grading_prompt(question: str, chunks: list[dict[str, Any]]) -> list[dict[str, str]]:
    listing = "\n\n".join(
        f"[{i}] from {c.get('filename', 'unknown')}\n{c['content'].strip()[:1200]}"
        for i, c in enumerate(chunks, start=1)
    )

    return [
        {
            "role": "user",
            "content": f"""You are grading retrieved passages for relevance before an assistant is allowed to answer from them.

Question:
{question.strip()}

Passages:
{listing}

For each passage decide whether it contains information that helps answer the question. A passage is relevant if it directly answers the question OR provides a necessary part of the answer (a step, a threshold, a condition, an exception). It is not relevant if it merely shares vocabulary or general topic.

Respond with JSON only, in this exact shape:
{{"gradings": [{{"index": 1, "relevant": true, "reason": "short reason"}}]}}

Include one entry for every passage, using the bracket numbers shown above.""",
        }
    ]


def build_small_talk_prompt(question: str, history: list[dict[str, str]]) -> list[dict[str, str]]:
    return [
        {
            "role": "user",
            "content": f"""You are the Internal Knowledge Assistant for {settings.COMPANY_NAME}, a logistics company. You answer employee questions about company SOPs, policies, and training guides.

The employee sent a greeting or a question about you rather than a document question. Reply in at most two sentences: be warm but brief, and state what you can help with. Do not invent any company information.

Conversation so far:
{format_history(history)}

Employee's message:
{question.strip()}""",
        }
    ]
