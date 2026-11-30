from __future__ import annotations

import math

import pytest

from rag_learning.config import Settings
from rag_learning.models import Chunk
from rag_learning.service import RAGService
from rag_learning.storage import SQLiteRepository


class FakeEmbedder:
    fingerprint = "fake:test-v1"

    def embed(self, texts):
        return [[float(len(text)), float(sum(map(ord, text)) % 997), 1.0] for text in texts]


class FakeGenerator:
    def generate(self, question, context):
        return f"依据检索资料回答：{question}。"


class FakeReranker:
    def score(self, query, documents):
        return [float(len(document)) for document in documents]


class FakeVectorStore:
    def __init__(self):
        self.items: dict[str, tuple[Chunk, list[float]]] = {}

    def upsert(self, chunks, embeddings):
        self.items.update({chunk.chunk_id: (chunk, vector) for chunk, vector in zip(chunks, embeddings, strict=True)})

    def query(self, embedding, limit):
        def cosine(vector):
            dot = sum(a * b for a, b in zip(vector, embedding, strict=True))
            norms = math.sqrt(sum(a * a for a in vector)) * math.sqrt(sum(b * b for b in embedding))
            return dot / norms if norms else 0.0

        ranked = sorted(self.items.items(), key=lambda row: (-cosine(row[1][1]), row[0]))
        return [(chunk_id, 1 - cosine(item[1])) for chunk_id, item in ranked[:limit]]

    def delete(self, chunk_ids):
        for chunk_id in chunk_ids:
            self.items.pop(chunk_id, None)

    def count(self):
        return len(self.items)


def make_service(tmp_path):
    settings = Settings(data_dir=tmp_path, chunk_size=250, chunk_overlap=30, retrieval_candidates=10)
    settings.validate()
    repository = SQLiteRepository(settings.sqlite_path)
    vector_store = FakeVectorStore()
    embedder = FakeEmbedder()
    service = RAGService(settings, repository, vector_store, embedder, FakeGenerator(), FakeReranker())
    return service, repository, vector_store


def test_ingest_query_delete_round_trip(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    document = service.ingest(
        "../lesson.md",
        "RAG 有索引阶段和查询阶段。\n\nBM25 检索关键词，RRF 融合排名。".encode(),
    )

    assert document.filename == "lesson.md"
    assert len(service.list_documents()) == 1
    assert vector_store.count() > 0
    result = service.query("RRF 如何融合排名？", include_debug=True)
    assert "依据检索资料" in result["answer"]
    assert result["sources"][0]["filename"] == "lesson.md"
    assert result["debug"]

    assert service.delete_document(document.document_id)
    assert repository.all_chunks() == []
    assert vector_store.count() == 0
    assert not service.delete_document(document.document_id)


def test_failed_vector_indexing_rolls_back_database_and_upload(tmp_path):
    service, repository, _ = make_service(tmp_path)

    class BrokenVectorStore(FakeVectorStore):
        def upsert(self, chunks, embeddings):
            super().upsert(chunks, embeddings)
            raise RuntimeError("simulated partial write")

    service.vector_store = BrokenVectorStore()
    with pytest.raises(RuntimeError, match="partial write"):
        service.ingest("lesson.txt", b"Rollback this indexed lesson.")

    assert repository.all_chunks() == []
    assert service.vector_store.count() == 0
    assert list(service.settings.upload_dir.glob("*")) == []


def test_embedding_change_requires_rebuild(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"A short lesson about retrieval.")
    service.embedder = type("ChangedEmbedder", (), {"fingerprint": "fake:changed", "embed": FakeEmbedder.embed})()
    service.index_mismatch = True

    with pytest.raises(RuntimeError, match="Rebuild the index"):
        service.query("retrieval")

    assert service.rebuild_index() == document.chunk_count
    assert not service.index_mismatch
    assert repository.get_index_fingerprint() == "fake:changed"
    assert vector_store.count() == document.chunk_count


def test_upload_rejects_oversized_content(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.settings = Settings(data_dir=tmp_path, max_upload_bytes=8)

    with pytest.raises(ValueError, match="upload limit"):
        service.ingest("lesson.txt", b"x" * 9)


def test_empty_question_is_rejected_before_retrieval(tmp_path):
    service, _, _ = make_service(tmp_path)

    with pytest.raises(ValueError, match="must not be empty"):
        service.query("   ")


def test_ingest_rejects_embedding_count_mismatch_without_side_effects(tmp_path):
    service, repository, vector_store = make_service(tmp_path)

    class BrokenEmbedder:
        fingerprint = "fake:wrong-count"

        def embed(self, texts):
            return []

    service.embedder = BrokenEmbedder()
    with pytest.raises(ValueError, match="different number of vectors"):
        service.ingest("lesson.txt", b"A lesson that should not be saved.")

    assert repository.all_chunks() == []
    assert vector_store.count() == 0
    assert list(service.settings.upload_dir.glob("*")) == []


def test_rebuild_failure_preserves_previous_fingerprint_and_vectors(tmp_path):
    service, repository, vector_store = make_service(tmp_path)
    document = service.ingest("lesson.txt", b"A lesson that already has vectors.")
    original_fingerprint = repository.get_index_fingerprint()
    original_count = vector_store.count()

    class BrokenEmbedder:
        fingerprint = "fake:rebuild-fails"

        def embed(self, texts):
            return []

    service.embedder = BrokenEmbedder()
    with pytest.raises(ValueError, match="different number of vectors"):
        service.rebuild_index()

    assert repository.get_index_fingerprint() == original_fingerprint
    assert vector_store.count() == original_count == document.chunk_count
    assert service.index_mismatch is False


def test_query_debug_contains_ranked_retrieval_stages(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.ingest("lesson.md", "RAG uses retrieval and BM25 ranking.".encode())

    result = service.query("BM25 ranking", include_debug=True)
    debug = result["debug"]

    assert debug["rerank_enabled"] is False
    assert set(debug["timings_ms"]) == {"bm25", "vector", "rrf", "rerank", "generation", "total"}
    assert debug["candidate_counts"]["final"] == 1
    assert all(value >= 0 for value in debug["timings_ms"].values())
    assert all(debug["candidate_counts"][stage] == len(items)
               for stage, items in debug["stages"].items())
    assert list(debug["stages"]) == ["bm25", "vector", "rrf", "rerank"]
    assert debug["stages"]["rerank"] == []
    for stage_name in ("bm25", "vector", "rrf"):
        candidates = debug["stages"][stage_name]
        assert candidates
        assert [candidate["rank"] for candidate in candidates] == list(range(1, len(candidates) + 1))
        assert all(
            {"chunk_id", "filename", "page_number", "text", "score", "score_label"} <= candidate.keys()
            for candidate in candidates
        )
        assert all(candidate["filename"] == "lesson.md" for candidate in candidates)


def test_rerank_debug_reports_candidates_when_enabled(tmp_path):
    service, _, _ = make_service(tmp_path)
    service.settings = Settings(
        data_dir=tmp_path, chunk_size=250, chunk_overlap=30, retrieval_candidates=10,
        rerank_provider="cross_encoder",
    )
    service.ingest("lesson.md", b"BM25 and vector results are fused by reciprocal rank fusion.")

    debug = service.query("BM25 RRF", include_debug=True)["debug"]

    assert debug["rerank_enabled"] is True
    assert debug["stages"]["rerank"]
    reranked = debug["stages"]["rerank"]
    assert [candidate["rank"] for candidate in reranked] == list(range(1, len(reranked) + 1))
    assert all(candidate["score_label"] == "reranker" for candidate in reranked)


def test_debug_is_omitted_when_not_requested_and_empty_index_is_consistent(tmp_path):
    service, _, _ = make_service(tmp_path)

    empty = service.query("question", include_debug=True)
    assert empty["debug"]["stages"] == {"bm25": [], "vector": [], "rrf": [], "rerank": []}
    assert empty["debug"]["rerank_enabled"] is False
    assert empty["debug"]["candidate_counts"]["final"] == 0

    service.ingest("lesson.txt", b"A small searchable lesson.")
    assert service.query("searchable", include_debug=False)["debug"] is None
