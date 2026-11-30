"""BM25, vector retrieval, reciprocal-rank fusion, and optional reranking."""

from __future__ import annotations

import re
import math
from collections import Counter
from collections.abc import Sequence

from .models import Chunk


def tokenize(text: str) -> list[str]:
    try:
        import jieba

        return [token.strip().lower() for token in jieba.cut(text) if token.strip()]
    except ImportError:
        return re.findall(r"[\u4e00-\u9fff]|[a-zA-Z0-9]+", text.lower())


class BM25Retriever:
    def __init__(self):
        self.chunks: list[Chunk] = []
        self._tokens: list[list[str]] = []
        self._index = None

    def rebuild(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self._tokens = [tokenize(chunk.text) for chunk in self.chunks]
        if not self.chunks:
            self._index = None
            return
        try:
            from rank_bm25 import BM25Okapi

            self._index = BM25Okapi(self._tokens)
        except ImportError:
            self._index = _SimpleBM25(self._tokens)

    def search(self, query: str, limit: int) -> list[tuple[Chunk, float]]:
        if self._index is None:
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        query_terms = set(query_tokens)
        scores = self._index.get_scores(query_tokens)
        ranked_matches = (
            (index, float(score))
            for index, score in enumerate(scores)
            if query_terms.intersection(self._tokens[index])
        )
        ranked = sorted(ranked_matches, key=lambda item: (-item[1], item[0]))
        return [(self.chunks[index], score) for index, score in ranked[:limit]]


class _SimpleBM25:
    """Small BM25 fallback so the core ranking logic remains runnable without the extra."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.corpus = corpus
        self.k1, self.b = k1, b
        self.lengths = [len(tokens) for tokens in corpus]
        self.average_length = sum(self.lengths) / len(self.lengths) if corpus else 0
        document_frequency: Counter[str] = Counter()
        self.term_frequencies = [Counter(tokens) for tokens in corpus]
        for frequencies in self.term_frequencies:
            document_frequency.update(frequencies.keys())
        self.idf = {
            term: math.log(1 + (len(corpus) - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in document_frequency.items()
        }

    def get_scores(self, query_tokens: list[str]) -> list[float]:
        scores = [0.0] * len(self.corpus)
        for index, frequencies in enumerate(self.term_frequencies):
            length_norm = self.k1 * (1 - self.b + self.b * self.lengths[index] / self.average_length) if self.average_length else 0
            for term in query_tokens:
                frequency = frequencies.get(term, 0)
                if frequency:
                    scores[index] += self.idf[term] * frequency * (self.k1 + 1) / (frequency + length_norm)
        return scores


def reciprocal_rank_fusion(
    bm25_results: Sequence[tuple[Chunk, float]],
    vector_results: Sequence[tuple[str, float]],
    chunks_by_id: dict[str, Chunk],
    *,
    rrf_k: int = 60,
) -> list[Chunk]:
    """Fuse rankings by stable chunk ID, with one-based ranks and deterministic tie-breaking."""
    scores: dict[str, float] = {}
    ranks: dict[str, dict[str, int]] = {}
    for source, results in (("bm25", bm25_results), ("vector", vector_results)):
        seen: set[str] = set()
        for rank, item in enumerate(results, start=1):
            chunk_id = item[0].chunk_id if source == "bm25" else item[0]
            if chunk_id in seen:
                continue
            seen.add(chunk_id)
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            ranks.setdefault(chunk_id, {})[source] = rank

    ordered = sorted(scores, key=lambda key: (-scores[key], key))
    return [
        Chunk(
            chunk_id=chunks_by_id[key].chunk_id,
            document_id=chunks_by_id[key].document_id,
            source=chunks_by_id[key].source,
            text=chunks_by_id[key].text,
            page_number=chunks_by_id[key].page_number,
            rank_score=scores[key],
            vector_rank=ranks.get(key, {}).get("vector"),
            bm25_rank=ranks.get(key, {}).get("bm25"),
        )
        for key in ordered
        if key in chunks_by_id
    ]


def apply_reranking(query: str, candidates: Sequence[Chunk], reranker, top_k: int) -> list[Chunk]:
    if not candidates:
        return []
    scores = reranker.score(query, [chunk.text for chunk in candidates])
    if len(scores) != len(candidates):
        raise ValueError("Reranker returned a different number of scores than requested")
    ranked = sorted(
        zip(candidates, scores, strict=True),
        key=lambda item: (-float(item[1]), -(item[0].rank_score or 0.0), item[0].chunk_id),
    )
    return [
        Chunk(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            source=chunk.source,
            text=chunk.text,
            page_number=chunk.page_number,
            rank_score=chunk.rank_score,
            vector_rank=chunk.vector_rank,
            bm25_rank=chunk.bm25_rank,
            rerank_score=float(score),
        )
        for chunk, score in ranked[:top_k]
    ]
