"""Compare BM25, embedding, RRF, and configured reranking on the teaching corpus."""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_learning.chunking import chunk_pages
from rag_learning.config import Settings
from rag_learning.models import Chunk, TextPage
from rag_learning.providers import create_providers
from rag_learning.retrieval import BM25Retriever, apply_reranking, reciprocal_rank_fusion


def cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return dot / (left_norm * right_norm)


def metrics(ranked_ids: list[str], relevant_id: str, k: int) -> tuple[float, float]:
    rank = ranked_ids.index(relevant_id) + 1 if relevant_id in ranked_ids else None
    return float(rank is not None and rank <= k), 1 / rank if rank else 0.0


def main() -> None:
    settings = Settings.from_env()
    settings.validate()
    embedder, _, reranker = create_providers(settings)
    sample_path = ROOT / "data" / "examples" / "rag_intro.md"
    pages = [TextPage(sample_path.read_text(encoding="utf-8"))]
    pieces = chunk_pages(pages, max_chars=250, overlap=40)
    chunks = [
        Chunk(f"sample:{index}", "sample", sample_path.name, text, page)
        for index, (text, page) in enumerate(pieces)
    ]
    examples = json.loads((ROOT / "data" / "examples" / "qa.json").read_text(encoding="utf-8"))
    vectors = embedder.embed([chunk.text for chunk in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding provider returned an unexpected number of vectors")

    bm25 = BM25Retriever()
    bm25.rebuild(chunks)
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    methods = {name: [] for name in ("BM25", "Vector", "BM25 + Vector (RRF)", "RRF + reranker")}
    for example in examples:
        relevant_id = next(
            chunk.chunk_id for chunk in chunks if example["relevant_snippet"] in chunk.text
        )
        query = example["question"]
        lexical = bm25.search(query, len(chunks))
        query_vector = embedder.embed([query])[0]
        vector = sorted(
            ((chunk.chunk_id, cosine(query_vector, vectors[index])) for index, chunk in enumerate(chunks)),
            key=lambda result: (-result[1], result[0]),
        )
        fused = reciprocal_rank_fusion(lexical, vector, chunk_by_id, rrf_k=settings.rrf_k)
        reranked = apply_reranking(query, fused, reranker, len(fused))
        rankings = {
            "BM25": [chunk.chunk_id for chunk, _ in lexical],
            "Vector": [chunk_id for chunk_id, _ in vector],
            "BM25 + Vector (RRF)": [chunk.chunk_id for chunk in fused],
            "RRF + reranker": [chunk.chunk_id for chunk in reranked],
        }
        for name, ranked_ids in rankings.items():
            methods[name].append(metrics(ranked_ids, relevant_id, k=3))

    print(f"Queries: {len(examples)} | Relevant passages: {len(chunks)} | Hit Rate@3 / MRR")
    for name, scores in methods.items():
        hit_rate = sum(score[0] for score in scores) / len(scores)
        mrr = sum(score[1] for score in scores) / len(scores)
        print(f"{name:24} {hit_rate:.3f} / {mrr:.3f}")
    print("Metrics are illustrative only: the bundled evaluation set has three questions.")


if __name__ == "__main__":
    main()
