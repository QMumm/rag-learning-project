"""SQLite metadata/chunk store plus a Chroma adapter containing only vector data."""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from .models import Chunk, Document


class SQLiteRepository:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.executescript(
                """
                PRAGMA journal_mode = WAL;
                CREATE TABLE IF NOT EXISTS documents (
                    document_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    stored_path TEXT NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
                    source TEXT NOT NULL,
                    text TEXT NOT NULL,
                    page_number INTEGER,
                    chunk_index INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )

    def add_document(self, document: Document, chunks: Sequence[Chunk]) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO documents VALUES (?, ?, ?, ?, ?)",
                (document.document_id, document.filename, document.stored_path, document.size_bytes, document.created_at),
            )
            connection.executemany(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                [
                    (chunk.chunk_id, chunk.document_id, chunk.source, chunk.text, chunk.page_number, index)
                    for index, chunk in enumerate(chunks)
                ],
            )

    def list_documents(self) -> list[Document]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT d.*, COUNT(c.chunk_id) AS chunk_count FROM documents d
                   LEFT JOIN chunks c USING(document_id) GROUP BY d.document_id ORDER BY d.created_at DESC"""
            ).fetchall()
        return [self._document(row) for row in rows]

    def get_document(self, document_id: str) -> Document | None:
        with self._connect() as connection:
            row = connection.execute(
                """SELECT d.*, COUNT(c.chunk_id) AS chunk_count FROM documents d
                   LEFT JOIN chunks c USING(document_id) WHERE d.document_id = ? GROUP BY d.document_id""",
                (document_id,),
            ).fetchone()
        return self._document(row) if row else None

    def delete_document(self, document_id: str) -> list[Chunk]:
        chunks = self.chunks_for_document(document_id)
        with self._connect() as connection:
            connection.execute("DELETE FROM documents WHERE document_id = ?", (document_id,))
        return chunks

    def chunks_for_document(self, document_id: str) -> list[Chunk]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM chunks WHERE document_id = ? ORDER BY chunk_index", (document_id,)
            ).fetchall()
        return [self._chunk(row) for row in rows]

    def all_chunks(self) -> list[Chunk]:
        with self._connect() as connection:
            rows = connection.execute(
                """SELECT c.*, d.filename AS source FROM chunks c JOIN documents d USING(document_id)
                   ORDER BY d.created_at, c.chunk_index"""
            ).fetchall()
        return [self._chunk(row, source=row["source"]) for row in rows]

    def get_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        if not chunk_ids:
            return {}
        placeholders = ",".join("?" for _ in chunk_ids)
        with self._connect() as connection:
            rows = connection.execute(
                f"""SELECT c.*, d.filename AS source FROM chunks c JOIN documents d USING(document_id)
                    WHERE c.chunk_id IN ({placeholders})""",
                list(chunk_ids),
            ).fetchall()
        return {row["chunk_id"]: self._chunk(row, source=row["source"]) for row in rows}

    def get_index_fingerprint(self) -> str | None:
        with self._connect() as connection:
            row = connection.execute("SELECT value FROM settings WHERE key='embedding_fingerprint'").fetchone()
        return row["value"] if row else None

    def set_index_fingerprint(self, fingerprint: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO settings(key, value) VALUES('embedding_fingerprint', ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (fingerprint,),
            )

    @staticmethod
    def _document(row: sqlite3.Row) -> Document:
        return Document(
            document_id=row["document_id"], filename=row["filename"], stored_path=row["stored_path"],
            size_bytes=row["size_bytes"], chunk_count=row["chunk_count"], created_at=row["created_at"],
        )

    @staticmethod
    def _chunk(row: sqlite3.Row, source: str | None = None) -> Chunk:
        return Chunk(
            chunk_id=row["chunk_id"], document_id=row["document_id"], source=source or row["source"],
            text=row["text"], page_number=row["page_number"],
        )


class ChromaVectorStore:
    def __init__(self, persist_dir: Path, fingerprint: str):
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError("ChromaDB is required. Install project dependencies with `pip install -e .`.") from exc
        persist_dir.mkdir(parents=True, exist_ok=True)
        collection_suffix = hashlib.sha256(fingerprint.encode("utf-8")).hexdigest()[:12]
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=f"rag_chunks_{collection_suffix}", metadata={"hnsw:space": "cosine"}
        )

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if not chunks:
            return
        if len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have exactly one embedding")
        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=[list(vector) for vector in embeddings],
            metadatas=[{"document_id": chunk.document_id, "source": chunk.source} for chunk in chunks],
        )

    def query(self, embedding: Sequence[float], limit: int) -> list[tuple[str, float]]:
        result = self._collection.query(query_embeddings=[list(embedding)], n_results=limit)
        ids = result.get("ids", [[]])[0]
        distances = result.get("distances", [[]])[0]
        return list(zip(ids, distances, strict=False))

    def delete(self, chunk_ids: Sequence[str]) -> None:
        if chunk_ids:
            self._collection.delete(ids=list(chunk_ids))

    def count(self) -> int:
        return int(self._collection.count())
