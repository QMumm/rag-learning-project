from rag_learning.models import Chunk
from rag_learning.retrieval import apply_reranking, reciprocal_rank_fusion


def chunk(chunk_id: str) -> Chunk:
    return Chunk(chunk_id=chunk_id, document_id="doc", source="file.md", text=chunk_id)


def test_rrf_fuses_and_deduplicates_by_chunk_id():
    chunks = {key: chunk(key) for key in ("a", "b", "c")}
    fused = reciprocal_rank_fusion(
        [(chunks["a"], 1.0), (chunks["b"], 0.5)],
        [("b", 0.1), ("c", 0.2), ("a", 0.3)],
        chunks,
        rrf_k=60,
    )

    assert [item.chunk_id for item in fused] == ["b", "a", "c"]
    assert fused[0].bm25_rank == 2
    assert fused[0].vector_rank == 1
    assert len({item.chunk_id for item in fused}) == 3


def test_reranker_changes_order_and_preserves_ranks():
    candidates = [
        Chunk("a", "doc", "file.md", "a", rank_score=0.04, bm25_rank=1),
        Chunk("b", "doc", "file.md", "b", rank_score=0.03, vector_rank=1),
    ]

    class Reranker:
        def score(self, query, documents):
            return [0.1, 0.9]

    result = apply_reranking("query", candidates, Reranker(), top_k=1)

    assert [item.chunk_id for item in result] == ["b"]
    assert result[0].vector_rank == 1
    assert result[0].rerank_score == 0.9


def test_rrf_ignores_candidates_without_metadata():
    fused = reciprocal_rank_fusion([], [("unknown", 0.1)], {}, rrf_k=60)

    assert fused == []
