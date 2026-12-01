"""
Search & Indexing Engine for Cortex.
High-performance SQLite FTS5 (BM25) + Dense Vector Embeddings + Reciprocal Rank Fusion (RRF).
"""

import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from cortex.embeddings import (
    EmbeddingsClient,
    cosine_similarity,
    deserialize_vector,
    serialize_vector,
)
from cortex.vault import VaultManager, VaultNote


STOP_WORDS = {"to", "the", "a", "an", "in", "on", "of", "and", "or", "for", "is", "at", "by", "with", "it", "this", "that"}


def build_fts5_query(query: str, match_all: bool = True) -> str:
    """Sanitize user query string for SQLite FTS5 match syntax."""
    cleaned = "".join(c if c.isalnum() or c in (" ", "-", "_", ":", ".") else " " for c in query)
    tokens = [t.strip() for t in cleaned.split() if t.strip()]
    if not tokens:
        return ""

    # Filter stop words if multi-token
    if len(tokens) > 1:
        significant = [t for t in tokens if t.lower() not in STOP_WORDS] or tokens
    else:
        significant = tokens

    terms = []
    for t in significant:
        if t.isalnum():
            terms.append(f'"{t}"*')
        else:
            terms.append(f'"{t}"')

    op = " AND " if match_all else " OR "
    return op.join(terms)


class SearchEngine:
    def __init__(self, db_path: Path, embeddings_client: Optional[EmbeddingsClient] = None):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.embeddings = embeddings_client
        self._init_db()

    def _get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self):
        with self._get_connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS notes_meta (
                    id TEXT PRIMARY KEY,
                    rel_path TEXT UNIQUE,
                    title TEXT NOT NULL,
                    type TEXT NOT NULL,
                    tags TEXT,
                    summary TEXT,
                    updated_at TEXT,
                    mtime REAL,
                    embedding BLOB
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_meta_type ON notes_meta(type);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_meta_mtime ON notes_meta(mtime);")

            # Ensure status and superseded_by columns exist
            try:
                conn.execute("ALTER TABLE notes_meta ADD COLUMN status TEXT DEFAULT 'active';")
            except Exception:
                pass
            try:
                conn.execute("ALTER TABLE notes_meta ADD COLUMN superseded_by TEXT;")
            except Exception:
                pass

            # FTS5 Virtual Table
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts USING fts5(
                    id UNINDEXED,
                    rel_path UNINDEXED,
                    title,
                    type,
                    tags,
                    error_signature,
                    content,
                    tokenize='porter unicode61'
                );
                """
            )
            conn.commit()

    def wipe_index(self):
        """Wipe disposable cache for clean full rebuild."""
        with self._get_connection() as conn:
            conn.execute("DELETE FROM notes_meta;")
            conn.execute("DELETE FROM notes_fts;")
            conn.commit()

    def index_note(self, note: VaultNote, generate_embedding: bool = True):
        rel_path = note.rel_path
        tags_str = ", ".join(note.tags)
        summary = note.summary
        error_sig = note.error_signature
        content = note.body

        embedding_blob = None
        if generate_embedding and self.embeddings:
            embed_text = f"{note.title}\n{summary}\n{tags_str}"
            if error_sig:
                embed_text += f"\nError: {error_sig}"
            vec = self.embeddings.embed_text(embed_text)
            if vec:
                embedding_blob = serialize_vector(vec)

        note_status = getattr(note, "status", "active")
        note_superseded_by = getattr(note, "superseded_by", None)

        with self._get_connection() as conn:
            # Delete old FTS row
            conn.execute("DELETE FROM notes_fts WHERE id = ?;", (note.id,))
            # Insert into FTS
            conn.execute(
                """
                INSERT INTO notes_fts(id, rel_path, title, type, tags, error_signature, content)
                VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (note.id, rel_path, note.title, note.note_type, tags_str, error_sig, content),
            )
            # Upsert into meta
            if embedding_blob:
                conn.execute(
                    """
                    INSERT INTO notes_meta(id, rel_path, title, type, tags, summary, updated_at, mtime, embedding, status, superseded_by)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        rel_path=excluded.rel_path,
                        title=excluded.title,
                        type=excluded.type,
                        tags=excluded.tags,
                        summary=excluded.summary,
                        updated_at=excluded.updated_at,
                        mtime=excluded.mtime,
                        embedding=excluded.embedding,
                        status=excluded.status,
                        superseded_by=excluded.superseded_by;
                    """,
                    (note.id, rel_path, note.title, note.note_type, tags_str, summary, str(note.mtime), note.mtime, embedding_blob, note_status, note_superseded_by),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO notes_meta(id, rel_path, title, type, tags, summary, updated_at, mtime, status, superseded_by)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(id) DO UPDATE SET
                        rel_path=excluded.rel_path,
                        title=excluded.title,
                        type=excluded.type,
                        tags=excluded.tags,
                        summary=excluded.summary,
                        updated_at=excluded.updated_at,
                        mtime=excluded.mtime,
                        status=excluded.status,
                        superseded_by=excluded.superseded_by;
                    """,
                    (note.id, rel_path, note.title, note.note_type, tags_str, summary, str(note.mtime), note.mtime, note_status, note_superseded_by),
                )
            conn.commit()

    def remove_note(self, rel_path: str):
        with self._get_connection() as conn:
            conn.execute("DELETE FROM notes_fts WHERE rel_path = ?;", (rel_path,))
            conn.execute("DELETE FROM notes_meta WHERE rel_path = ?;", (rel_path,))
            conn.commit()

    def sync_vault(self, vault: VaultManager, force_rebuild: bool = False) -> Dict[str, int]:
        """Incremental or full vault sync."""
        if force_rebuild:
            self.wipe_index()

        notes = vault.list_all_notes()
        disk_paths = {n.rel_path: n for n in notes}

        with self._get_connection() as conn:
            rows = conn.execute("SELECT rel_path, mtime FROM notes_meta;").fetchall()
            indexed_map = {r[0]: r[1] for r in rows}

        added = 0
        updated = 0
        removed = 0

        # Delete removed notes
        for indexed_path in list(indexed_map.keys()):
            if indexed_path not in disk_paths:
                self.remove_note(indexed_path)
                removed += 1

        # Index new or updated notes
        for rel_path, note in disk_paths.items():
            prev_mtime = indexed_map.get(rel_path)
            if prev_mtime is None:
                self.index_note(note)
                added += 1
            elif note.mtime > prev_mtime + 0.001:
                self.index_note(note)
                updated += 1

        return {"added": added, "updated": updated, "removed": removed, "total": len(disk_paths)}

    def search_hybrid(
        self,
        query: str,
        note_type: Optional[str] = None,
        limit: int = 5,
        rrf_k: float = 60.0,
        min_vector_similarity: float = 0.62,
        include_superseded: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Execute BM25 FTS5 search + Vector search and merge rankings with Reciprocal Rank Fusion.
        """
        if not query or not query.strip():
            return []

        bm25_ranks: Dict[str, int] = {}
        meta_cache: Dict[str, Dict[str, Any]] = {}

        # 1. BM25 Search via FTS5 (Try AND first, fallback to OR if few results)
        for match_all in [True, False]:
            fts_query = build_fts5_query(query, match_all=match_all)
            if not fts_query:
                continue

            sql = """
                SELECT id, rel_path, title, type, tags, bm25(notes_fts) as rank
                FROM notes_fts
                WHERE notes_fts MATCH ?
            """
            params: List[Any] = [fts_query]
            if note_type:
                sql += " AND type = ?"
                params.append(note_type)
            sql += " ORDER BY rank ASC LIMIT 50;"

            with self._get_connection() as conn:
                try:
                    rows = conn.execute(sql, params).fetchall()
                    for rank_idx, r in enumerate(rows):
                        nid = r[0]
                        if nid not in bm25_ranks:
                            bm25_ranks[nid] = rank_idx + 1
                            meta_cache[nid] = {
                                "id": r[0],
                                "rel_path": r[1],
                                "title": r[2],
                                "type": r[3],
                                "tags": [t.strip() for t in r[4].split(",") if t.strip()] if r[4] else [],
                            }
                except Exception:
                    pass

            if len(bm25_ranks) >= limit:
                break

        # 2. Vector Search (if embeddings available, with cosine threshold)
        vec_ranks: Dict[str, int] = {}
        if self.embeddings:
            query_vec = self.embeddings.embed_text(query)
            if query_vec:
                with self._get_connection() as conn:
                    v_sql = "SELECT id, rel_path, title, type, tags, summary, embedding FROM notes_meta WHERE embedding IS NOT NULL"
                    v_params: List[Any] = []
                    if note_type:
                        v_sql += " AND type = ?"
                        v_params.append(note_type)
                    rows = conn.execute(v_sql, v_params).fetchall()

                    scores = []
                    for r in rows:
                        nid = r[0]
                        emb_blob = r[6]
                        doc_vec = deserialize_vector(emb_blob)
                        sim = cosine_similarity(query_vec, doc_vec)
                        if sim >= min_vector_similarity:
                            scores.append((nid, sim, r))

                    scores.sort(key=lambda x: x[1], reverse=True)
                    for rank_idx, (nid, sim, r) in enumerate(scores[:50]):
                        vec_ranks[nid] = rank_idx + 1
                        if nid not in meta_cache:
                            meta_cache[nid] = {
                                "id": r[0],
                                "rel_path": r[1],
                                "title": r[2],
                                "type": r[3],
                                "tags": [t.strip() for t in r[4].split(",") if t.strip()] if r[4] else [],
                                "summary": r[5] or "",
                            }

        # 3. Reciprocal Rank Fusion & Status Check
        all_ids = set(bm25_ranks.keys()).union(set(vec_ranks.keys()))
        if not all_ids:
            return []

        # Pull missing metadata (summary, status, superseded_by)
        placeholders = ",".join("?" for _ in all_ids)
        with self._get_connection() as conn:
            rows = conn.execute(
                f"SELECT id, summary, status, superseded_by FROM notes_meta WHERE id IN ({placeholders})",
                list(all_ids),
            ).fetchall()
            for nid, summary, status, superseded_by in rows:
                if nid not in meta_cache:
                    meta_cache[nid] = {"id": nid}
                meta_cache[nid]["summary"] = summary or ""
                meta_cache[nid]["status"] = status or "active"
                meta_cache[nid]["superseded_by"] = superseded_by

        fused: List[Tuple[str, float]] = []
        for nid in all_ids:
            score = 0.0
            if nid in bm25_ranks:
                score += 1.0 / (rrf_k + bm25_ranks[nid])
            if nid in vec_ranks:
                score += 1.0 / (rrf_k + vec_ranks[nid])

            # Down-rank superseded notes if include_superseded is False
            info = meta_cache.get(nid, {})
            is_superseded = info.get("status") == "superseded"
            if is_superseded and not include_superseded:
                score *= 0.20  # Heavy discount

            fused.append((nid, score))

        fused.sort(key=lambda x: x[1], reverse=True)

        results = []
        for nid, score in fused[:limit]:
            info = meta_cache.get(nid, {})
            summary = info.get("summary", "")
            is_superseded = info.get("status") == "superseded"
            if is_superseded:
                by = info.get("superseded_by") or "newer architecture"
                summary = f"⚠️ [SUPERSEDED by {by}] {summary}"

            results.append(
                {
                    "path": info.get("rel_path", ""),
                    "id": nid,
                    "title": info.get("title", ""),
                    "type": info.get("type", "general"),
                    "summary": summary,
                    "tags": info.get("tags", []),
                    "status": info.get("status", "active"),
                    "superseded_by": info.get("superseded_by"),
                    "score": round(score, 5),
                }
            )

        return results

    def get_stats(self) -> Dict[str, Any]:
        with self._get_connection() as conn:
            total_notes = conn.execute("SELECT count(*) FROM notes_meta;").fetchone()[0]
            embedded_notes = conn.execute("SELECT count(*) FROM notes_meta WHERE embedding IS NOT NULL;").fetchone()[0]
            type_counts = dict(conn.execute("SELECT type, count(*) FROM notes_meta GROUP BY type;").fetchall())
        return {
            "total_notes": total_notes,
            "embedded_notes": embedded_notes,
            "type_breakdown": type_counts,
            "cache_file": str(self.db_path),
            "cache_size_bytes": self.db_path.stat().st_size if self.db_path.is_file() else 0,
        }
