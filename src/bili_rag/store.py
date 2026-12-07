"""SQLite persistence and in-memory NumPy cosine similarity vector store."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .embedder import l2_normalize
from .models import ChunkRecord, DocumentInfo


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class SQLiteVectorStore:
    """Persist documents, chunk metadata, and normalized float32 embeddings in SQLite."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        if str(db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._init_schema()

        self._chunks: list[ChunkRecord] = []
        self._matrix: np.ndarray = np.zeros((0, 0), dtype=np.float32)
        self._embedding_dim: int = 0
        self._version: int = 0
        self._reload_memory_index()

    @property
    def version(self) -> int:
        """Monotonic counter bumped on every store mutation for index synchronization."""
        return self._version

    @property
    def embedding_dim(self) -> int:
        return self._embedding_dim

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    doc_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    bvid TEXT NOT NULL DEFAULT '',
                    url TEXT NOT NULL DEFAULT '',
                    source_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_documents_hash ON documents(content_hash);

                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    bvid TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL,
                    url TEXT NOT NULL DEFAULT '',
                    start_sec REAL,
                    end_sec REAL,
                    content TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
                CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(content_hash);
                """
            )
            self._conn.commit()

    def _reload_memory_index(self) -> None:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT chunk_id, doc_id, bvid, title, url, start_sec, end_sec,
                       chunk_index, content, content_hash, embedding, embedding_dim
                FROM chunks
                ORDER BY doc_id ASC, chunk_index ASC
                """
            ).fetchall()

            chunks: list[ChunkRecord] = []
            vectors: list[np.ndarray] = []
            dim = 0
            for row in rows:
                dim = int(row["embedding_dim"])
                vec = np.frombuffer(row["embedding"], dtype=np.float32)
                if vec.shape[0] != dim:
                    raise ValueError(
                        f"Corrupted vector dimension for chunk {row['chunk_id']}: expected {dim}, got {vec.shape[0]}"
                    )
                chunks.append(
                    ChunkRecord(
                        chunk_id=row["chunk_id"],
                        doc_id=row["doc_id"],
                        bvid=row["bvid"],
                        title=row["title"],
                        url=row["url"],
                        start_sec=row["start_sec"],
                        end_sec=row["end_sec"],
                        chunk_index=int(row["chunk_index"]),
                        content=row["content"],
                        content_hash=row["content_hash"],
                    )
                )
                vectors.append(vec.copy())

            self._chunks = chunks
            self._embedding_dim = dim
            if vectors:
                self._matrix = np.vstack(vectors).astype(np.float32, copy=False)
            else:
                self._matrix = np.zeros((0, 0), dtype=np.float32)
            self._version += 1

    def get_chunks(self) -> list[ChunkRecord]:
        with self._lock:
            return list(self._chunks)

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def find_document_by_hash(self, content_hash: str) -> DocumentInfo | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE content_hash = ? LIMIT 1",
                (content_hash,),
            ).fetchone()
            return self._row_to_doc(row) if row else None

    def get_cached_embeddings(self, content_hashes: list[str]) -> dict[str, np.ndarray]:
        """Fetch existing normalized embeddings by chunk content_hash for incremental reuse."""
        if not content_hashes:
            return {}
        unique_hashes = list(dict.fromkeys(content_hashes))
        cached: dict[str, np.ndarray] = {}
        with self._lock:
            placeholders = ",".join("?" for _ in unique_hashes)
            rows = self._conn.execute(
                f"SELECT content_hash, embedding, embedding_dim FROM chunks WHERE content_hash IN ({placeholders})",
                unique_hashes,
            ).fetchall()
            for row in rows:
                h = row["content_hash"]
                if h not in cached:
                    vec = np.frombuffer(row["embedding"], dtype=np.float32).copy()
                    if vec.shape[0] == int(row["embedding_dim"]):
                        cached[h] = vec
        return cached

    def upsert_document(
        self,
        *,
        doc_id: str,
        title: str,
        bvid: str,
        url: str,
        source_type: str,
        doc_content_hash: str,
        chunks: list[ChunkRecord],
        embeddings: np.ndarray,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        """Insert or replace a document and its chunk vectors atomically."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings length mismatch")
        if not chunks:
            raise ValueError("Cannot store document with zero chunks")

        normalized_vecs = l2_normalize(embeddings)
        dim = int(normalized_vecs.shape[1])
        now = _utc_now_iso()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)

        with self._lock:
            if self._embedding_dim and dim != self._embedding_dim:
                raise ValueError(
                    f"Embedding dimension mismatch: store has dim={self._embedding_dim}, got dim={dim}"
                )
            existing = self._conn.execute(
                "SELECT created_at FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            created_at = existing["created_at"] if existing else now
            status = "updated" if existing else "ingested"

            with self._conn:
                self._conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self._conn.execute(
                    """
                    INSERT INTO documents (
                        doc_id, title, bvid, url, source_type, content_hash,
                        metadata_json, chunk_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(doc_id) DO UPDATE SET
                        title = excluded.title,
                        bvid = excluded.bvid,
                        url = excluded.url,
                        source_type = excluded.source_type,
                        content_hash = excluded.content_hash,
                        metadata_json = excluded.metadata_json,
                        chunk_count = excluded.chunk_count,
                        updated_at = excluded.updated_at
                    """,
                    (
                        doc_id,
                        title,
                        bvid,
                        url,
                        source_type,
                        doc_content_hash,
                        meta_json,
                        len(chunks),
                        created_at,
                        now,
                    ),
                )
                self._conn.executemany(
                    """
                    INSERT INTO chunks (
                        chunk_id, doc_id, chunk_index, bvid, title, url,
                        start_sec, end_sec, content, content_hash,
                        embedding, embedding_dim, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.chunk_index,
                            chunk.bvid,
                            chunk.title,
                            chunk.url,
                            chunk.start_sec,
                            chunk.end_sec,
                            chunk.content,
                            chunk.content_hash,
                            np.asarray(vec, dtype=np.float32).tobytes(),
                            dim,
                            now,
                        )
                        for chunk, vec in zip(chunks, normalized_vecs)
                    ],
                )
            self._reload_memory_index()
            return status

    def delete_document(self, doc_id: str) -> int:
        """Delete a document and its chunks; return number of removed chunks."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM chunks WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            chunk_cnt = int(row["cnt"]) if row else 0
            with self._conn:
                cur = self._conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            if cur.rowcount == 0:
                return 0
            self._reload_memory_index()
            return chunk_cnt

    def dense_search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[ChunkRecord, float]]:
        """Compute exact cosine similarity via NumPy dot product over normalized embeddings."""
        if top_k <= 0:
            return []
        with self._lock:
            if not self._chunks or self._matrix.size == 0:
                return []
            q = l2_normalize(query_vec)
            if q.shape[0] != self._matrix.shape[1]:
                raise ValueError(
                    f"Query embedding dim {q.shape[0]} != store embedding dim {self._matrix.shape[1]}"
                )
            scores = self._matrix @ q
            n = len(scores)
            k = min(top_k, n)
            if k < n:
                top_idx = np.argpartition(scores, -k)[-k:]
                top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
            else:
                top_idx = np.argsort(scores)[::-1]
            return [(self._chunks[int(idx)], float(scores[int(idx)])) for idx in top_idx]

    def list_documents(self) -> list[DocumentInfo]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM documents ORDER BY updated_at DESC, doc_id ASC"
            ).fetchall()
            return [self._row_to_doc(row) for row in rows]

    def stats(self) -> dict[str, Any]:
        with self._lock:
            docs = self.list_documents()
            return {
                "document_count": len(docs),
                "chunk_count": len(self._chunks),
                "embedding_dim": self._embedding_dim,
                "documents": [
                    {
                        "doc_id": d.doc_id,
                        "title": d.title,
                        "bvid": d.bvid,
                        "url": d.url,
                        "source_type": d.source_type,
                        "chunk_count": d.chunk_count,
                        "content_hash": d.content_hash,
                        "updated_at": d.updated_at,
                    }
                    for d in docs
                ],
            }

    @staticmethod
    def _row_to_doc(row: sqlite3.Row) -> DocumentInfo:
        return DocumentInfo(
            doc_id=row["doc_id"],
            title=row["title"],
            bvid=row["bvid"],
            url=row["url"],
            source_type=row["source_type"],
            content_hash=row["content_hash"],
            chunk_count=int(row["chunk_count"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata_json"] or "{}"),
        )
