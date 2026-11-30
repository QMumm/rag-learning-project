"""Compare retrieval methods on the bundled teaching corpus.

The evaluation set is intentionally small and synthetic, but it uses explicit
passage labels so that one question can have more than one relevant chunk and
unanswerable questions can be kept separate from retrieval-quality scores.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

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


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Return the fraction of the first *k* results that are relevant."""
    if k <= 0 or not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / k


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Return the fraction of labelled relevant passages found in the first *k*."""
    if k <= 0 or not relevant_ids:
        return 0.0
    return len(set(ranked_ids[:k]) & relevant_ids) / len(relevant_ids)


def ndcg_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Compute binary-gain nDCG@k for a set of relevant passage IDs."""
    if k <= 0 or not relevant_ids:
        return 0.0
    gains = [1.0 if item in relevant_ids else 0.0 for item in ranked_ids[:k]]
    dcg = sum(gain / math.log2(rank + 2) for rank, gain in enumerate(gains))
    ideal_hits = min(len(relevant_ids), k)
    ideal_dcg = sum(1.0 / math.log2(rank + 2) for rank in range(ideal_hits))
    return dcg / ideal_dcg if ideal_dcg else 0.0


def reciprocal_rank(ranked_ids: list[str], relevant_ids: set[str]) -> float:
    """Return the reciprocal rank of the first relevant result."""
    if not relevant_ids:
        return 0.0
    for rank, item in enumerate(ranked_ids, start=1):
        if item in relevant_ids:
            return 1.0 / rank
    return 0.0


def ranking_metrics(ranked_ids: list[str], relevant_ids: set[str], k: int) -> dict[str, float]:
    """Return the metrics used by the CLI for one answerable query."""
    return {
        "precision": precision_at_k(ranked_ids, relevant_ids, k),
        "recall": recall_at_k(ranked_ids, relevant_ids, k),
        "ndcg": ndcg_at_k(ranked_ids, relevant_ids, k),
        "hit_rate": float(bool(set(ranked_ids[:k]) & relevant_ids)),
        "mrr": reciprocal_rank(ranked_ids, relevant_ids),
    }


def _relevant_chunk_ids(chunks: list[Chunk], snippets: list[str], question: str) -> set[str]:
    relevant: set[str] = set()
    for snippet in snippets:
        matches = {chunk.chunk_id for chunk in chunks if snippet in chunk.text}
        if not matches:
            raise ValueError(f"Evaluation label not found for {question!r}: {snippet!r}")
        relevant.update(matches)
    return relevant


def _load_examples() -> list[dict[str, Any]]:
    examples = json.loads((ROOT / "data" / "examples" / "qa.json").read_text(encoding="utf-8"))
    if not isinstance(examples, list) or not examples:
        raise ValueError("The evaluation set must contain at least one example")
    for example in examples:
        if not isinstance(example.get("question"), str):
            raise ValueError("Every evaluation example needs a question")
        snippets = example.get("relevant_snippets", [])
        if not isinstance(snippets, list) or not all(isinstance(item, str) for item in snippets):
            raise ValueError("relevant_snippets must be a list of strings")
        if bool(example.get("answerable", bool(snippets))) != bool(snippets):
            raise ValueError("answerable must match whether relevant_snippets is empty")
    return examples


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
    examples = _load_examples()
    vectors = embedder.embed([chunk.text for chunk in chunks])
    if len(vectors) != len(chunks):
        raise RuntimeError("Embedding provider returned an unexpected number of vectors")

    bm25 = BM25Retriever()
    bm25.rebuild(chunks)
    chunk_by_id = {chunk.chunk_id: chunk for chunk in chunks}
    method_names = ("BM25", "Vector", "BM25 + Vector (RRF)", "RRF + reranker")
    method_scores: dict[str, list[dict[str, float]]] = {name: [] for name in method_names}
    answerable_count = 0
    no_answer_count = 0

    for example in examples:
        relevant_ids = _relevant_chunk_ids(chunks, example["relevant_snippets"], example["question"])
        if not relevant_ids:
            no_answer_count += 1
            continue
        answerable_count += 1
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
            method_scores[name].append(ranking_metrics(ranked_ids, relevant_ids, k=3))

    print(
        f"Queries: {len(examples)} | Answerable: {answerable_count} | "
        f"No-answer: {no_answer_count} | Chunks: {len(chunks)}"
    )
    print("Scores are averaged over answerable queries; no-answer rows are excluded from retrieval metrics.")
    print("Method                   P@3    R@3   nDCG@3  Hit@3    MRR")
    for name, scores in method_scores.items():
        if not scores:
            print(f"{name:24} no answerable queries")
            continue
        averages = {key: sum(score[key] for score in scores) / len(scores) for key in scores[0]}
        print(
            f"{name:24} {averages['precision']:.3f}  {averages['recall']:.3f}  "
            f"{averages['ndcg']:.3f}  {averages['hit_rate']:.3f}  {averages['mrr']:.3f}"
        )
    print("The bundled corpus and labels are synthetic teaching data, not a production benchmark.")


if __name__ == "__main__":
    main()
