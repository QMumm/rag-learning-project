"""Coordinates document ingestion and the end-to-end RAG query pipeline."""

from __future__ import annotations

import uuid
from functools import wraps
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Protocol

from .chunking import chunk_pages
from .config import Settings
from .ingestion import parse_document
from .models import Chunk, Document
from .providers import EmbeddingProvider, GenerationProvider, Reranker
from .retrieval import BM25Retriever, apply_reranking, reciprocal_rank_fusion


def _serialized(method):
    """Keep the in-memory BM25 index and persistent stores consistent in one process."""
    @wraps(method)
    def wrapper(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class Repository(Protocol):
    def add_document(self, document: Document, chunks: list[Chunk]) -> None: ...
    def list_documents(self) -> list[Document]: ...
    def get_document(self, document_id: str) -> Document | None: ...
    def delete_document(self, document_id: str) -> list[Chunk]: ...
    def chunks_for_document(self, document_id: str) -> list[Chunk]: ...
    def all_chunks(self) -> list[Chunk]: ...
    def get_chunks(self, chunk_ids: list[str]) -> dict[str, Chunk]: ...
    def get_index_fingerprint(self) -> str | None: ...
    def set_index_fingerprint(self, fingerprint: str) -> None: ...


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None: ...
    def query(self, embedding: list[float], limit: int) -> list[tuple[str, float]]: ...
    def delete(self, chunk_ids: list[str]) -> None: ...
    def count(self) -> int: ...


class RAGService:
    def __init__(
        self,
        settings: Settings,
        repository: Repository,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        generator: GenerationProvider,
        reranker: Reranker,
    ):
        self.settings = settings
        self.repository = repository
        self.vector_store = vector_store
        self.embedder = embedder
        self.generator = generator
        self.reranker = reranker
        self._lock = RLock()
        self.bm25 = BM25Retriever()
        self.bm25.rebuild(repository.all_chunks())
        stored_fingerprint = repository.get_index_fingerprint()
        if stored_fingerprint is None and not repository.all_chunks():
            repository.set_index_fingerprint(embedder.fingerprint)
            stored_fingerprint = embedder.fingerprint
        self.index_mismatch = stored_fingerprint != embedder.fingerprint

    @_serialized
    def ingest(self, filename: str, content: bytes) -> Document:
        if self.index_mismatch:
            raise RuntimeError("Embedding configuration changed. Rebuild the index before uploading documents.")
        if len(content) > self.settings.max_upload_bytes:
            raise ValueError(f"File exceeds the {self.settings.max_upload_bytes}-byte upload limit")
        pages = parse_document(filename, content)
        pieces = chunk_pages(pages, max_chars=self.settings.chunk_size, overlap=self.settings.chunk_overlap)
        if not pieces:
            raise ValueError("No text chunks were created from this file")

        document_id = str(uuid.uuid4())
        safe_name = Path(filename).name.replace("\x00", "") or "upload"
        suffix = Path(safe_name).suffix.lower()
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        stored_path = self.settings.upload_dir / f"{document_id}{suffix}"
        chunks = [
            Chunk(
                chunk_id=f"{document_id}:{index}", document_id=document_id,
                source=safe_name, text=text, page_number=page,
            )
            for index, (text, page) in enumerate(pieces)
        ]
        vectors = self.embedder.embed([chunk.text for chunk in chunks])
        if len(vectors) != len(chunks):
            raise ValueError("Embedding provider returned a different number of vectors than requested")

        document = Document(
            document_id=document_id,
            filename=safe_name,
            stored_path=str(stored_path),
            size_bytes=len(content),
            chunk_count=len(chunks),
            created_at=datetime.now(UTC).isoformat(),
        )
        stored_path.write_bytes(content)
        saved = False
        index_attempted = False
        try:
            self.repository.add_document(document, chunks)
            saved = True
            index_attempted = True
            self.vector_store.upsert(chunks, vectors)
        except Exception:
            try:
                if index_attempted:
                    self.vector_store.delete([chunk.chunk_id for chunk in chunks])
            finally:
                if saved:
                    self.repository.delete_document(document_id)
                stored_path.unlink(missing_ok=True)
            raise
        self.bm25.rebuild(self.repository.all_chunks())
        return document

    def list_documents(self) -> list[Document]:
        return self.repository.list_documents()

    @_serialized
    def delete_document(self, document_id: str) -> bool:
        document = self.repository.get_document(document_id)
        if document is None:
            return False
        chunks = self.repository.chunks_for_document(document_id)
        self.vector_store.delete([chunk.chunk_id for chunk in chunks])
        self.repository.delete_document(document_id)
        Path(document.stored_path).unlink(missing_ok=True)
        self.bm25.rebuild(self.repository.all_chunks())
        return True

    @_serialized
    def rebuild_index(self) -> int:
        """Build into this embedding provider's collection, then commit its fingerprint."""
        chunks = self.repository.all_chunks()
        batch_size = 64
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            vectors = self.embedder.embed([chunk.text for chunk in batch])
            if len(vectors) != len(batch):
                raise ValueError("Embedding provider returned a different number of vectors than requested")
            self.vector_store.upsert(batch, vectors)
        self.repository.set_index_fingerprint(self.embedder.fingerprint)
        self.index_mismatch = False
        return len(chunks)

    def health(self) -> dict[str, object]:
        return {
            "status": "needs_rebuild" if self.index_mismatch else "ok",
            "documents": len(self.repository.list_documents()),
            "chunks": len(self.repository.all_chunks()),
            "indexed_vectors": self.vector_store.count(),
            "embedding_fingerprint": self.embedder.fingerprint,
        }

    @_serialized
    def query(self, question: str, *, top_k: int | None = None, include_debug: bool = False) -> dict[str, object]:
        if self.index_mismatch:
            raise RuntimeError("Embedding configuration changed. Rebuild the index with POST /api/v1/index/rebuild.")
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty")
        if not self.repository.all_chunks():
            return {
                "answer": "当前知识库中没有找到相关资料。",
                "sources": [],
                "debug": (
                    {
                        "stages": {"bm25": [], "vector": [], "rrf": [], "rerank": []},
                        "rerank_enabled": self.settings.rerank_provider != "none",
                    }
                    if include_debug
                    else None
                ),
            }
        top_k = top_k or self.settings.default_top_k
        candidates = self.settings.retrieval_candidates
        bm25_results = self.bm25.search(question, candidates)
        query_vectors = self.embedder.embed([question])
        if len(query_vectors) != 1:
            raise ValueError("Embedding provider did not return exactly one query vector")
        vector_results = self.vector_store.query(query_vectors[0], candidates)
        ids = [chunk.chunk_id for chunk, _ in bm25_results] + [chunk_id for chunk_id, _ in vector_results]
        chunks_by_id = self.repository.get_chunks(ids)
        fused = reciprocal_rank_fusion(
            bm25_results, vector_results, chunks_by_id, rrf_k=self.settings.rrf_k
        )
        rerank_enabled = self.settings.rerank_provider != "none"
        reranked = (
            apply_reranking(question, fused[:candidates], self.reranker, candidates)
            if rerank_enabled
            else []
        )
        ranked = reranked[:top_k] if rerank_enabled else fused[:top_k]
        if not ranked:
            return {
                "answer": "当前知识库中没有找到相关资料。",
                "sources": [],
                "debug": self._debug_payload(
                    include_debug=include_debug,
                    rerank_enabled=rerank_enabled,
                    bm25_results=bm25_results,
                    vector_results=vector_results,
                    fused=fused,
                    reranked=reranked,
                    chunks_by_id=chunks_by_id,
                ),
            }
        context = "\n\n".join(
            f"[来源: {chunk.source}{f', 第 {chunk.page_number} 页' if chunk.page_number else ''}]\n{chunk.text}"
            for chunk in ranked
        )
        answer = self.generator.generate(question, context)
        sources = [
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "filename": chunk.source,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "score": chunk.rerank_score if self.settings.rerank_provider != "none" else chunk.rank_score,
            }
            for chunk in ranked
        ]
        debug = self._debug_payload(
            include_debug=include_debug,
            rerank_enabled=rerank_enabled,
            bm25_results=bm25_results,
            vector_results=vector_results,
            fused=fused,
            reranked=reranked,
            chunks_by_id=chunks_by_id,
        )
        return {"answer": answer, "sources": sources, "debug": debug}

    @staticmethod
    def _debug_payload(
        *,
        include_debug: bool,
        rerank_enabled: bool,
        bm25_results: list[tuple[Chunk, float]],
        vector_results: list[tuple[str, float]],
        fused: list[Chunk],
        reranked: list[Chunk],
        chunks_by_id: dict[str, Chunk],
    ) -> dict[str, object] | None:
        if not include_debug:
            return None

        def candidate(chunk: Chunk, rank: int, score: float | None, score_label: str) -> dict[str, object]:
            return {
                "rank": rank,
                "chunk_id": chunk.chunk_id,
                "filename": chunk.source,
                "page_number": chunk.page_number,
                "text": chunk.text,
                "score": score,
                "score_label": score_label,
            }

        bm25 = [
            candidate(chunk, rank, float(score), "BM25")
            for rank, (chunk, score) in enumerate(bm25_results, start=1)
        ]
        # Chroma returns cosine distance: smaller values indicate closer vectors.
        vector = [
            candidate(chunks_by_id[chunk_id], rank, float(distance), "cosine distance (lower is better)")
            for rank, (chunk_id, distance) in enumerate(vector_results, start=1)
            if chunk_id in chunks_by_id
        ]
        rrf = [
            candidate(chunk, rank, float(chunk.rank_score or 0.0), "RRF")
            for rank, chunk in enumerate(fused, start=1)
        ]
        rerank = [
            candidate(chunk, rank, float(chunk.rerank_score or 0.0), "reranker")
            for rank, chunk in enumerate(reranked, start=1)
        ] if rerank_enabled else []
        return {
            "stages": {"bm25": bm25, "vector": vector, "rrf": rrf, "rerank": rerank},
            "rerank_enabled": rerank_enabled,
        }
