FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache

WORKDIR /app

# libgl/glib are pulled in by pdfplumber's image handling path.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-local-embeddings.txt ./
RUN pip install --upgrade pip && pip install -r requirements.txt

# Optional: bake in sentence-transformers for EMBEDDING_PROVIDER=local.
ARG INSTALL_LOCAL_EMBEDDINGS=false
RUN if [ "$INSTALL_LOCAL_EMBEDDINGS" = "true" ]; then \
        pip install -r requirements-local-embeddings.txt; \
    fi

COPY . .

RUN mkdir -p /app/data/documents /app/.cache

EXPOSE 8000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
