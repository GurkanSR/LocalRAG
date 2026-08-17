"""
Optimized SQLite Database Engine with Binary Vector (BLOB) storage and WAL concurrency.
"""

import sqlite3
from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional
import numpy as np

from config import DB_PATH


class DatabaseManager:
    """Handles SQLite persistence for documents, chunks, and high-performance binary vectors."""

    def __init__(self, db_path: str = str(DB_PATH)):
        self.db_path = db_path
        self.initialize_schema(reset=False)

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Yields a configured, thread-safe SQLite connection with WAL enabled."""
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            yield conn
            conn.commit()
        finally:
            conn.close()

    def initialize_schema(self, reset: bool = False) -> None:
        """Initializes tables, indexes, and vector binary structures."""
        with self.get_connection() as conn:
            if reset:
                conn.execute("DROP TABLE IF EXISTS chunks;")
                conn.execute("DROP TABLE IF EXISTS documents;")
                conn.execute("DROP TABLE IF EXISTS metadata;")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_path TEXT NOT NULL UNIQUE,
                    source_name TEXT NOT NULL,
                    title TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                """
            )

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    chunk_text TEXT NOT NULL,
                    embedding_model TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    embedding_blob BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY(document_id) REFERENCES documents(id) ON DELETE CASCADE,
                    UNIQUE(document_id, chunk_index)
                );
                """
            )

            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(document_id);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_docs_source ON documents(source_path);")

            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.execute("INSERT OR REPLACE INTO metadata(key, value) VALUES ('schema_version', '3_blob');")

    def upsert_document(
        self, source_path: str, source_name: str, title: str, raw_text: str, content_hash: str
    ) -> int:
        """Inserts or updates document. Deletes stale chunks on update."""
        with self.get_connection() as conn:
            existing = conn.execute(
                "SELECT id FROM documents WHERE source_path = ?", (source_path,)
            ).fetchone()

            if existing:
                doc_id = int(existing[0])
                conn.execute(
                    """
                    UPDATE documents
                    SET source_name = ?, title = ?, raw_text = ?, content_hash = ?, created_at = CURRENT_TIMESTAMP
                    WHERE id = ?
                    """,
                    (source_name, title, raw_text, content_hash, doc_id),
                )
                conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
                return doc_id

            cursor = conn.execute(
                """
                INSERT INTO documents (source_path, source_name, title, raw_text, content_hash)
                VALUES (?, ?, ?, ?, ?)
                """,
                (source_path, source_name, title, raw_text, content_hash),
            )
            return int(cursor.lastrowid)

    def insert_chunk(
        self,
        document_id: int,
        chunk_index: int,
        chunk_text: str,
        embedding_model: str,
        embedding_vector: List[float],
    ) -> None:
        """Serializes embedding vector directly to float32 binary buffer (BLOB)."""
        vec_array = np.array(embedding_vector, dtype=np.float32)
        blob_data = vec_array.tobytes()

        with self.get_connection() as conn:
            conn.execute(
                """
                INSERT INTO chunks (
                    document_id,
                    chunk_index,
                    chunk_text,
                    embedding_model,
                    embedding_dim,
                    embedding_blob
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    document_id,
                    chunk_index,
                    chunk_text,
                    embedding_model,
                    len(embedding_vector),
                    blob_data,
                ),
            )

    def load_all_chunks_vectorized(self) -> Dict[str, Any]:
        """
        Loads all chunks and converts binary blobs to a unified 2D NumPy array
        for ultra-fast vectorized cosine similarity.
        """
        with self.get_connection() as conn:
            rows = conn.execute(
                """
                SELECT
                    documents.id,
                    documents.source_name,
                    documents.source_path,
                    documents.title,
                    chunks.id,
                    chunks.chunk_index,
                    chunks.chunk_text,
                    chunks.embedding_model,
                    chunks.embedding_dim,
                    chunks.embedding_blob
                FROM chunks
                INNER JOIN documents ON documents.id = chunks.document_id
                ORDER BY chunks.id
                """
            ).fetchall()

            if not rows:
                return {"records": [], "matrix": np.empty((0, 0), dtype=np.float32)}

            records = []
            vectors = []

            for row in rows:
                raw_blob = row[9]
                dim = row[8]
                vec = np.frombuffer(raw_blob, dtype=np.float32)
                if vec.shape[0] != dim:
                    continue

                records.append(
                    {
                        "document_id": row[0],
                        "source_name": row[1],
                        "source_path": row[2],
                        "title": row[3],
                        "chunk_id": row[4],
                        "chunk_index": row[5],
                        "chunk_text": row[6],
                        "embedding_model": row[7],
                        "embedding_dim": dim,
                    }
                )
                vectors.append(vec)

            matrix = np.vstack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)
            return {"records": records, "matrix": matrix}

    def get_stats(self) -> Dict[str, int]:
        """Returns document and chunk counts."""
        with self.get_connection() as conn:
            doc_count = conn.execute("SELECT COUNT(*) FROM documents;").fetchone()[0]
            chunk_count = conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()[0]
            return {"documents": doc_count, "chunks": chunk_count}
