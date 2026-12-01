# Cortex Memory Engine

A file-first, human-auditable memory and pre-flight safety server for autonomous coding agents, exposing both a FastAPI REST API and Model Context Protocol (MCP) endpoints.

## Architecture

- **Markdown Vault (`cortex/vault.py`)**: Stores memories, architecture notes, and error resolutions as plain Markdown files with YAML frontmatter. No proprietary database lock-in; every note is readable and editable by hand.
- **Hybrid Search (`cortex/search.py`, `cortex/embeddings.py`)**: Combines SQLite FTS5 BM25 keyword search with optional local Ollama vector embeddings via Reciprocal Rank Fusion (RRF). Automatically falls back to pure FTS5 when Ollama is offline or disabled.
- **Live Vault Sync (`cortex/watcher.py`)**: Watches the Markdown vault directory with `watchfiles` and incrementally re-indexes edits on disk.
- **Pre-Flight Hazard Interceptor (`cortex/interceptor.py`)**: Sub-millisecond command auditor that flags or blocks destructive shell commands (`rm -rf /`, piped remote scripts, unsafe container/disk operations) before execution.
- **Temporal Lineage**: Supports superseding outdated notes so newer architectural decisions outrank obsolete ones in retrieval.

## Quickstart (Docker)

```bash
cp .env.example .env
docker compose up -d --build
```

Verify the server is healthy:

```bash
curl http://localhost:8766/health
```

Your Markdown notes are persisted locally under `./data/vault` and the SQLite index under `./data/cache`.

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export CORTEX_VAULT_PATH=./data/vault
export CORTEX_CACHE_PATH=./data/cache/index.db
export CORTEX_ENABLE_VECTORS=false

uvicorn cortex.server:app --host 0.0.0.0 --port 8766
```

## Running Tests

```bash
pip install pytest
python -m pytest -v
```

## API & MCP Endpoints

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | `GET` | Service status, indexed note count, and Ollama availability |
| `/api/search` | `POST` | Hybrid BM25 + vector search with optional type filtering |
| `/api/read` | `GET` | Read a specific Markdown note by path |
| `/api/store` | `POST` | Store a new structured memory or troubleshooting note |
| `/api/supersede` | `POST` | Mark an older note as superseded by a newer one |
| `/api/check` | `POST` | Run sub-millisecond pre-flight hazard check on a shell command |
| `/sse` / `/mcp` | `GET`/`POST` | Model Context Protocol endpoints for coding agents |

## Configuration

See [`.env.example`](.env.example) for all supported environment variables (`CORTEX_OLLAMA_URL`, `CORTEX_ENABLE_VECTORS`, `CORTEX_EMBEDDING_MODEL`, `CORTEX_VAULT_PATH`, `CORTEX_CACHE_PATH`, `CORTEX_PORT`).

## License

MIT
