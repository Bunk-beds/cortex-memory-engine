FROM python:3.12-slim

WORKDIR /app

# Install system dependencies (sqlite3 and curl for healthcheck)
RUN apt-get update && apt-get install -y --no-install-recommends \
    sqlite3 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY cortex /app/cortex

ENV PYTHONPATH=/app
ENV CORTEX_VAULT_PATH=/app/vault
ENV CORTEX_CACHE_PATH=/app/cache/index.db
ENV CORTEX_OLLAMA_URL=http://host.docker.internal:11434
ENV CORTEX_EMBEDDING_MODEL=nomic-embed-text
ENV CORTEX_PORT=8766
ENV CORTEX_HOST=0.0.0.0

EXPOSE 8766

CMD ["uvicorn", "cortex.server:app", "--host", "0.0.0.0", "--port", "8766"]
