# Internal Knowledge Base Agent (RAG POC)

An agentic RAG assistant over company SOPs, policy manuals, and training guides.
Employees ask questions in natural language and get answers **grounded in the
indexed documents, always cited** — and an explicit "I couldn't find this" when the
corpus doesn't cover the question.

Runs entirely on a laptop with `docker compose up`. LLM calls go to **Google
Gemini** by default; the provider is a one-line `.env` change.

---

## Quick start

```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=...   (get one at https://aistudio.google.com/apikey)

docker compose up -d db backend frontend       # start the stack
docker compose --profile ingest run --rm ingest # index the documents

# open http://localhost:8501
```

Four sample documents are included under `data/documents/`, so you can ask real
questions immediately. Drop your own PDF/DOCX/TXT/MD files into
`data/documents/sop/`, `policy/`, or `training_guide/` and re-run the ingest
command — or upload them from the UI sidebar.

| Service | URL |
| --- | --- |
| Chat UI | http://localhost:8501 |
| API docs (OpenAPI) | http://localhost:8000/docs |
| Health | http://localhost:8000/api/health?deep=true |

> **Port already in use?** The backend's host port comes from `BACKEND_PORT` in
> `.env` — change it if something else on your machine owns 8000. Only the host
> mapping changes; the frontend reaches the backend over the compose network at
> `http://backend:8000` regardless.

---

## Architecture

```mermaid
flowchart TB
    subgraph Client["Employee's browser"]
        UI[Chat UI — Streamlit]
    end
    subgraph Backend["Backend — FastAPI"]
        API[REST + WebSocket API]
        AG[Agentic layer — LangGraph]
    end
    subgraph LLMLayer["LLM layer"]
        ROUTER[Model router — LiteLLM]
        GEMINI[Google Gemini]
        OTHER[OpenAI / Anthropic]
        OLLAMA[Local Ollama — offline]
    end
    subgraph DataLayer["Data layer"]
        PG[(Postgres + pgvector)]
        DOCS[/Raw documents volume/]
        INGEST[Ingestion worker]
    end

    UI <--> API
    API --> AG
    AG --> ROUTER
    ROUTER --> GEMINI
    ROUTER --> OTHER
    ROUTER --> OLLAMA
    AG <--> PG
    INGEST --> DOCS
    INGEST --> PG
```

Five layers, each a separate concern, so any one can be replaced without touching
the others:

| Layer | Responsibility | Technology |
| --- | --- | --- |
| Frontend | Chat UI, citation display, session history | Streamlit |
| Backend | API, orchestration, session state | FastAPI |
| Agentic | Intent routing, query rewriting, retrieval, relevance grading, grounded generation, citation, fallback | LangGraph |
| LLM | Provider-agnostic chat + embedding calls | LiteLLM → Gemini / OpenAI / Anthropic / Ollama |
| Data | Documents, chunks, vectors, chat history | Postgres + pgvector |

The frontend talks to the backend **only over HTTP**, so swapping Streamlit for a
React app later is a frontend-only change.

---

## The agent graph

```mermaid
stateDiagram-v2
    [*] --> ClassifyIntent
    ClassifyIntent --> RewriteQuery: knowledge query
    ClassifyIntent --> DirectAnswer: greeting / out of scope
    RewriteQuery --> Retrieve
    Retrieve --> GradeRelevance
    GradeRelevance --> GenerateAnswer: relevant chunks found
    GradeRelevance --> RewriteQuery: nothing relevant, retry
    GradeRelevance --> NoAnswerFallback: retries exhausted
    GenerateAnswer --> CiteSources
    CiteSources --> [*]
    DirectAnswer --> [*]
    NoAnswerFallback --> [*]
```

What each node is for — and why it isn't just "vector search + one LLM call":

| Node | Purpose |
| --- | --- |
| `classify_intent` | Keeps "hi" from triggering a vector search, and declines out-of-scope requests |
| `rewrite_query` | Resolves follow-ups ("what about returns?") into standalone search queries using conversation history |
| `retrieve` | pgvector cosine similarity, optionally fused with Postgres full-text ranking (RRF) |
| `grade_relevance` | An LLM judges whether the retrieved passages actually answer the question. Similarity search *always* returns its top-k, however irrelevant — this is what stops the generator improvising around loosely-related SOP text |
| `generate_answer` | Grounded generation using the editable prompt in `config/system_prompt.md` |
| `cite_sources` | Attaches document, section, page, and exact excerpt for every `[n]` marker used |
| `no_answer_fallback` | Honest refusal with a named human to ask instead |

When grading rejects everything, control loops back to `rewrite_query`, which is
told which queries already failed so it tries different terminology. After
`MAX_RETRIEVAL_RETRIES` it stops and refuses rather than guessing.

---

## Configuration

Everything is set in `.env` — no code changes needed. Full list in `.env.example`.

### Switching LLM provider

| Setting | Result |
| --- | --- |
| `LLM_MODEL=gemini/gemini-2.5-flash` | Gemini Flash (default — fast, cheap) |
| `LLM_MODEL=gemini/gemini-2.5-pro` | Gemini Pro (highest quality) |
| `LLM_MODEL=openai/gpt-4.1` + `OPENAI_API_KEY` | OpenAI |
| `LLM_MODEL=anthropic/claude-sonnet-5` + `ANTHROPIC_API_KEY` | Claude |
| `LLM_MODEL=ollama/llama3.1` | Fully offline, no key (see below) |

`LLM_FAST_MODEL` is used for the cheap internal steps (intent, rewriting,
grading) so those don't cost main-model tokens. Leave it blank to use `LLM_MODEL`
for everything.

### Switching embeddings

Embeddings are configured **independently** of the chat model — they're a separate
service with their own dimension.

| `EMBEDDING_PROVIDER` | `EMBEDDING_MODEL` | `EMBEDDING_DIM` |
| --- | --- | --- |
| `gemini` | `gemini/text-embedding-004` | 768 |
| `openai` | `openai/text-embedding-3-small` | 1536 |
| `local` | `all-MiniLM-L6-v2` | 384 |

> **Changing the embedding model requires re-indexing.** Vectors from different
> models aren't comparable. The app detects the mismatch at startup and tells you
> exactly what to do. To re-index:
> `docker compose --profile ingest run --rm ingest --reset`

`EMBEDDING_PROVIDER=local` needs sentence-transformers, which isn't in the default
image (it pulls in ~2GB of torch). Enable it with:

```bash
docker compose build --build-arg INSTALL_LOCAL_EMBEDDINGS=true backend ingest
```

### Retrieval and agent tuning

| Setting | Default | Effect |
| --- | --- | --- |
| `RETRIEVAL_TOP_K` | 5 | Chunks passed to the generator |
| `MAX_RETRIEVAL_RETRIES` | 2 | Query-rewrite attempts before refusing |
| `RELEVANCE_GRADING_ENABLED` | true | Turn off to see how much the grader is doing |
| `HYBRID_SEARCH_ENABLED` | false | Add keyword ranking. Worth turning **on** for corpora full of form codes and SOP numbers |
| `SIMILARITY_THRESHOLD` | 0.25 | Floor for a chunk to reach the grader |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | Re-index after changing |

### The system prompt

`config/system_prompt.md` holds the grounding rules (answer only from context,
always cite, flag conflicts, refuse when unsure). It's mounted into the container
and re-read whenever it changes — **edit it and ask another question, no restart
needed.**

---

## Fully offline mode

No API key, no internet:

```bash
docker compose --profile offline up -d ollama
docker compose exec ollama ollama pull llama3.1

# in .env:
#   LLM_PROVIDER=ollama
#   LLM_MODEL=ollama/llama3.1
#   EMBEDDING_PROVIDER=local
#   EMBEDDING_MODEL=all-MiniLM-L6-v2
#   EMBEDDING_DIM=384

docker compose build --build-arg INSTALL_LOCAL_EMBEDDINGS=true backend ingest
docker compose up -d backend frontend
docker compose --profile ingest run --rm ingest --reset
```

---

## Verifying it works

The sample corpus is built for these checks.

**1. Groundedness + citation** — ask something with a precise answer:
> *What is the maximum load for a reach truck?*

Expect `1,600 kg` with a citation to Warehouse Safety SOP v3, section 4. The number
comes from a table, which is why the parser preserves tables as pipe-delimited rows.

**2. Refusal** — ask something the corpus doesn't cover:
> *What is the CEO's email address?*

Expect the no-answer fallback, rendered as an amber banner — never a guess.

**3. Conflict flagging** — the two SOPs deliberately disagree:
> *What's the indoor forklift speed limit?*

Warehouse Safety SOP v3 says 8 km/h; Loading Bay Operations SOP v1 says 10 km/h.
Expect the agent to surface **both** with citations rather than silently pick one.

**4. Scope guard**:
> *Write me a Python script to sort a list.*

Expect a polite redirect.

**5. Follow-up resolution** — ask *"How do I report a damaged shipment?"* then just
*"What about if it's over £500?"*. The second question only works if query
rewriting is using the conversation history.

Turn on **Show agent trace** in the sidebar to see which nodes ran, what queries
were searched, how many retries happened, and the grader's verdict per passage.

---

## Repository layout

```
.
├── docker-compose.yml
├── .env.example                  # every tunable parameter
├── config/system_prompt.md       # grounding rules, hot-reloaded
├── data/
│   ├── init.sql                  # extensions only; tables are applied by the app
│   └── documents/{sop,policy,training_guide}/
└── backend/
    ├── main.py                   # FastAPI entrypoint
    ├── config.py                 # Pydantic settings + startup validation
    ├── api/                      # chat, sessions, documents, health
    ├── agentic/
    │   ├── graph.py              # LangGraph wiring
    │   ├── prompts.py
    │   └── nodes/                # one file per node
    ├── llm_layer/                # router.py (chat), embeddings.py
    ├── data_layer/               # db, schema, repository, vector_search
    └── ingestion/                # parsers, chunker, pipeline, run (CLI)
└── frontend/app.py               # Streamlit chat UI
```

---

## API

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/api/chat` | POST | Ask a question, get answer + citations |
| `/api/chat/stream` | WebSocket | Token streaming with per-node progress events |
| `/api/sessions` | GET, POST | List / create sessions |
| `/api/sessions/{id}/messages` | GET | Session history |
| `/api/documents` | GET | Indexed documents |
| `/api/documents/upload` | POST | Upload a file into the ingestion folder |
| `/api/documents/ingest` | POST | Run ingestion (`?reset=true` to wipe first) |
| `/api/documents/{id}` | DELETE | Remove a document from the index |
| `/api/health` | GET | Readiness (`?deep=true` pings the providers) |
| `/api/config` | GET | Non-secret runtime config |

---

## Troubleshooting

**"Cannot reach the backend"** in the UI — the backend is still starting or crashed:
`docker compose logs -f backend`.

**Answers are all "I couldn't find this"** — nothing is indexed. Check
`curl localhost:8000/api/health` for `corpus.document_count`, then run the ingest
command.

**`EmbeddingDimensionMismatch` at startup** — you changed the embedding model
without re-indexing. Either restore the old `EMBEDDING_DIM` or run
`docker compose --profile ingest run --rm ingest --reset`.

**401 / authentication errors** — `GEMINI_API_KEY` is missing or invalid in `.env`.
Confirm with `curl "localhost:8000/api/health?deep=true"`. Note that `.env` is read
at container start, so `docker compose up -d --force-recreate backend` after editing it.

**Scanned PDFs produce nothing** — there's no OCR in this POC. The parser reports
the file as unreadable rather than indexing an empty document.

---

## POC scope

Deliberately **not** included, and what production would need:

| Area | Here | Production |
| --- | --- | --- |
| Auth | None — a free-text name labels sessions | SSO (Okta / Entra ID), per-user sessions |
| Document permissions | Every document visible to everyone | Role/department-scoped retrieval filters |
| Ingestion | Manual folder drop or UI upload | Scheduled sync from SharePoint / Confluence / Drive |
| Observability | stdout logs + per-answer trace | Structured logging, tracing (Langfuse/LangSmith), dashboards |
| Secrets | Plaintext `.env` | Secrets manager, TLS |
| Governance | None | PII redaction, audit trail of questions and answers |
| Evaluation | Manual checks above | Automated eval suite (e.g. RAGAS) on every prompt/index change |
| Scaling | One container per service | Horizontal backend, pooled/managed Postgres |

The layer boundaries are the point: each row above is a change to one layer, not a
rewrite.
