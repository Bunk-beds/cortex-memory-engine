"""
Cortex Memory Engine Server.
FastAPI implementation offering both high-speed REST API and standard Model Context Protocol (MCP) endpoints.
"""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from cortex.config import Config
from cortex.embeddings import EmbeddingsClient
from cortex.interceptor import HazardInterceptor
from cortex.search import SearchEngine
from cortex.vault import VaultManager
from cortex.watcher import VaultWatcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("cortex.server")

# Instantiate singletons
Config.ensure_directories()
vault_manager = VaultManager(Config.VAULT_PATH)
embeddings_client = (
    EmbeddingsClient(Config.OLLAMA_URL, Config.EMBEDDING_MODEL) if Config.ENABLE_VECTORS else None
)
search_engine = SearchEngine(Config.CACHE_PATH, embeddings_client)
hazard_interceptor = HazardInterceptor(search_engine)
vault_watcher = VaultWatcher(vault_manager, search_engine)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: sync vault into cache and start file watcher
    logger.info("Initializing Cortex cache sync from disk...")
    sync_stats = search_engine.sync_vault(vault_manager)
    logger.info(f"Initial sync complete: {sync_stats}")
    await vault_watcher.start()
    yield
    # Shutdown
    await vault_watcher.stop()
    logger.info("Cortex shutdown complete.")


app = FastAPI(
    title="Cortex Autonomous Agent Memory Engine",
    description="File-First, Human-Auditable, Token-Zero Cognitive Memory & Pre-Flight Interceptor",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- REST Models ---
class SearchRequest(BaseModel):
    query: str = Field(..., description="Semantic or keyword search query")
    type: Optional[str] = Field(None, description="Filter by note type (e.g. troubleshooting, architecture)")
    limit: Optional[int] = Field(5, description="Maximum number of results (default: 5)")
    include_superseded: Optional[bool] = Field(False, description="Whether to include superseded notes (default: False)")


class StoreRequest(BaseModel):
    title: str = Field(..., description="Title of the memory or error note")
    content: Optional[str] = Field("", description="Main body or context")
    type: Optional[str] = Field("general", description="Note type: troubleshooting, architecture, decision, etc.")
    tags: Optional[List[str]] = Field(default_factory=list, description="List of keyword tags")
    error_signature: Optional[str] = Field(None, description="Exact compiler or runtime error signature")
    root_cause: Optional[str] = Field(None, description="Underlying cause of the problem")
    solution: Optional[str] = Field(None, description="Exact verified shell command or code solution")
    affected_systems: Optional[List[str]] = Field(default_factory=list, description="List of systems/services")
    related_wikilinks: Optional[List[str]] = Field(default_factory=list, description="Titles of related notes")
    id: Optional[str] = Field(None, description="Custom unique ID/slug")


class SupersedeRequest(BaseModel):
    old_target: str = Field(..., description="Path, slug, or ID of the note being superseded")
    new_target: str = Field(..., description="Path, slug, or ID of the newer superseding note")
    reason: Optional[str] = Field(None, description="Explanation of why the older note was superseded")


class CheckRequest(BaseModel):
    command: str = Field(..., description="Terminal shell command proposed for execution")


# --- REST Endpoints ---
@app.get("/health")
def health_check():
    stats = search_engine.get_stats()
    embed_ok = embeddings_client.is_available() if embeddings_client else False
    return {
        "status": "healthy",
        "service": "cortex-brain",
        "version": "1.0.0",
        "vault_path": str(Config.VAULT_PATH),
        "total_notes": stats["total_notes"],
        "embeddings_provider": "ollama",
        "embeddings_status": "online" if embed_ok else "offline",
    }


@app.post("/api/search")
def api_search(req: SearchRequest):
    results = search_engine.search_hybrid(
        query=req.query,
        note_type=req.type,
        limit=req.limit or Config.DEFAULT_SEARCH_LIMIT,
        rrf_k=Config.RRF_K,
        include_superseded=req.include_superseded or False,
    )
    return {"query": req.query, "count": len(results), "results": results}


@app.get("/api/read")
def api_read(path: str = Query(..., description="Relative path, slug, or ID of note")):
    note = vault_manager.read_note(path)
    if not note:
        raise HTTPException(status_code=404, detail=f"Note not found: {path}")
    return {
        "id": note.id,
        "path": note.rel_path,
        "title": note.title,
        "type": note.note_type,
        "metadata": note.metadata,
        "summary": note.summary,
        "error_signature": note.error_signature,
        "tags": note.tags,
        "body": note.body,
        "mtime": note.mtime,
    }


@app.post("/api/supersede")
def api_supersede(req: SupersedeRequest):
    old_note, new_note = vault_manager.supersede_note(
        old_target=req.old_target,
        new_target=req.new_target,
        reason=req.reason,
    )
    if not old_note or not new_note:
        raise HTTPException(
            status_code=404,
            detail=f"Could not find one or both notes: old='{req.old_target}', new='{req.new_target}'",
        )
    search_engine.index_note(old_note)
    search_engine.index_note(new_note)
    return {
        "status": "superseded",
        "old_note": {
            "id": old_note.id,
            "path": old_note.rel_path,
            "title": old_note.title,
            "status": old_note.status,
            "superseded_by": old_note.superseded_by,
        },
        "new_note": {
            "id": new_note.id,
            "path": new_note.rel_path,
            "title": new_note.title,
            "supersedes": new_note.supersedes,
        },
    }


@app.post("/api/store")
def api_store(req: StoreRequest):
    note = vault_manager.store_note(
        title=req.title,
        content=req.content or "",
        note_type=req.type or "general",
        tags=req.tags,
        error_signature=req.error_signature,
        root_cause=req.root_cause,
        solution=req.solution,
        affected_systems=req.affected_systems,
        related_wikilinks=req.related_wikilinks,
        custom_id=req.id,
    )
    if not note:
        raise HTTPException(status_code=500, detail="Failed to save note to disk")
    # Immediate index update
    search_engine.index_note(note)
    return {
        "status": "saved",
        "id": note.id,
        "path": note.rel_path,
        "title": note.title,
        "type": note.note_type,
    }


@app.post("/api/check")
def api_check(req: CheckRequest):
    return hazard_interceptor.audit_command(req.command)


@app.post("/api/reindex")
def api_reindex(force: bool = Body(False, embed=True)):
    stats = search_engine.sync_vault(vault_manager, force_rebuild=force)
    return {"status": "reindexed", "stats": stats}


@app.get("/api/stats")
def api_stats():
    return search_engine.get_stats()


# --- MCP Protocol Handlers ---
MCP_TOOLS = [
    {
        "name": "memory_search",
        "description": "Fast hybrid search (BM25 + Ollama vectors) returning surgical 1-line pointers (~40 tokens) for errors, blueprints, and architecture.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "The search term, error message, or concept to recall."},
                "type": {
                    "type": "string",
                    "description": "Optional category filter: troubleshooting, architecture, decision, blueprint, hardware, fact, rule, general.",
                },
                "limit": {"type": "integer", "description": "Number of results to return (default: 5).", "default": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_read",
        "description": "Retrieve the complete Markdown document and verified solution for a note using its relative path or ID.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "The relative path (e.g. troubleshooting/docker-nvml.md) or note ID to read."},
            },
            "required": ["path"],
        },
    },
    {
        "name": "memory_store",
        "description": "Store a verified solution, architecture blueprint, or project fact directly into the human-auditable Markdown vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Clear, descriptive title."},
                "type": {
                    "type": "string",
                    "description": "Category: troubleshooting, architecture, decision, blueprint, hardware, fact, rule, general.",
                    "default": "general",
                },
                "content": {"type": "string", "description": "Context and explanation."},
                "error_signature": {"type": "string", "description": "Exact error output or stack trace (if troubleshooting)."},
                "root_cause": {"type": "string", "description": "Why the error occurred."},
                "solution": {"type": "string", "description": "The exact verified command or code that fixed the issue."},
                "tags": {"type": "array", "items": {"type": "string"}, "description": "Keyword tags for indexing."},
            },
            "required": ["title"],
        },
    },
    {
        "name": "memory_preflight_check",
        "description": "Sub-millisecond static analyzer to verify that a proposed terminal command does not violate safety policies or cause known hazards.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The bash/shell command you plan to run."},
            },
            "required": ["command"],
        },
    },
    {
        "name": "memory_supersede",
        "description": "Establish temporal lineage by superseding an obsolete technical note or error fix with a newer note.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "old_path": {"type": "string", "description": "Relative path, slug, or ID of the note being superseded."},
                "new_path": {"type": "string", "description": "Relative path, slug, or ID of the newer superseding note."},
                "reason": {"type": "string", "description": "Reason why the older note was superseded."},
            },
            "required": ["old_path", "new_path"],
        },
    },
    {
        "name": "memory_status",
        "description": "Get real-time statistics of the Cortex memory vault, total notes, and cache status.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def handle_mcp_call(method: str, params: dict, msg_id: Any) -> dict:
    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "cortex-brain", "version": "1.0.0"},
            },
        }
    elif method == "notifications/initialized":
        return {}
    elif method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}
    elif method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": MCP_TOOLS}}
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments", {})

        if name == "memory_search":
            results = search_engine.search_hybrid(
                query=args.get("query", ""),
                note_type=args.get("type"),
                limit=args.get("limit", 5),
            )
            output = f"🔍 Cortex Recall: Found {len(results)} matches for '{args.get('query')}':\n\n"
            for r in results:
                output += f"• [{r['type'].upper()}] **{r['title']}** (`{r['path']}`)\n"
                if r.get("summary"):
                    output += f"  Summary: {r['summary']}\n"
                if r.get("tags"):
                    output += f"  Tags: #{', #'.join(r['tags'])}\n"
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": output.strip()}]},
            }

        elif name == "memory_read":
            note = vault_manager.read_note(args.get("path", ""))
            if not note:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"content": [{"type": "text", "text": f"Error: Note not found: {args.get('path')}"}], "isError": True},
                }
            full_text = f"# {note.title}\nPath: `{note.rel_path}` | Type: `{note.note_type}`\n\n{note.body}"
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {"content": [{"type": "text", "text": full_text}]},
            }

        elif name == "memory_store":
            note = vault_manager.store_note(
                title=args.get("title", ""),
                content=args.get("content", ""),
                note_type=args.get("type", "general"),
                tags=args.get("tags", []),
                error_signature=args.get("error_signature"),
                root_cause=args.get("root_cause"),
                solution=args.get("solution"),
            )
            if not note:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"content": [{"type": "text", "text": "Error: Failed to store note to vault."}], "isError": True},
                }
            search_engine.index_note(note)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": f"✅ Stored to vault: `{note.rel_path}` (ID: {note.id})",
                        }
                    ]
                },
            }

        elif name == "memory_preflight_check":
            res = hazard_interceptor.audit_command(args.get("command", ""))
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, indent=2)}]
                },
            }

        elif name == "memory_supersede":
            old_note, new_note = vault_manager.supersede_note(
                old_target=args.get("old_path", ""),
                new_target=args.get("new_path", ""),
                reason=args.get("reason"),
            )
            if not old_note or not new_note:
                return {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": f"Error: Could not locate one or both notes ('{args.get('old_path')}', '{args.get('new_path')}').",
                            }
                        ],
                        "isError": True,
                    },
                }
            search_engine.index_note(old_note)
            search_engine.index_note(new_note)
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [
                        {
                            "type": "text",
                            "text": f"✅ Temporal lineage linked:\n• Obsolete note: `{old_note.rel_path}` (marked superseded)\n• New architecture: `{new_note.rel_path}`\n• Reason: {args.get('reason') or 'None specified'}",
                        }
                    ]
                },
            }

        elif name == "memory_status":
            stats = search_engine.get_stats()
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(stats, indent=2)}]
                },
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method {name} not found"},
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Unsupported method {method}"},
    }


@app.post("/mcp")
async def mcp_post(request: Request):
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"jsonrpc": "2.0", "error": {"code": -32700, "message": "Parse error"}})

    method = body.get("method", "")
    params = body.get("params", {})
    msg_id = body.get("id")

    res = handle_mcp_call(method, params, msg_id)
    return JSONResponse(res)


@app.get("/sse")
async def mcp_sse(request: Request):
    """Server-Sent Events endpoint for MCP clients."""

    async def event_generator():
        yield f"event: endpoint\ndata: /mcp\n\n"
        while True:
            if await request.is_disconnected():
                break
            await asyncio.sleep(15)
            yield f": keepalive\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
