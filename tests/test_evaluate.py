import importlib.util
import math
from pathlib import Path


_MODULE_PATH = Path(__file__).parents[1] / "scripts" / "evaluate.py"
_SPEC = importlib.util.spec_from_file_location("rag_evaluate", _MODULE_PATH)
assert _SPEC and _SPEC.loader
_evaluate = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_evaluate)


def test_precision_recall_and_ndcg_support_multiple_relevant_chunks():
    ranked = ["wrong", "relevant-b", "relevant-a", "other"]
    relevant = {"relevant-a", "relevant-b"}

    assert _evaluate.precision_at_k(ranked, relevant, 3) == 2 / 3
    assert _evaluate.recall_at_k(ranked, relevant, 3) == 1.0
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    assert _evaluate.ndcg_at_k(ranked, relevant, 3) == expected


def test_ranking_metrics_reports_hit_and_first_relevant_rank():
    scores = _evaluate.ranking_metrics(["noise", "target", "other"], {"target"}, 3)

    assert scores == {
        "precision": 1 / 3,
        "recall": 1.0,
        "ndcg": 1 / math.log2(3),
        "hit_rate": 1.0,
        "mrr": 0.5,
    }


def test_empty_relevance_is_explicitly_undefined_for_retrieval_scores():
    assert _evaluate.precision_at_k(["a"], set(), 3) == 0.0
    assert _evaluate.recall_at_k(["a"], set(), 3) == 0.0
    assert _evaluate.ndcg_at_k(["a"], set(), 3) == 0.0
    assert _evaluate.reciprocal_rank(["a"], set()) == 0.0


def test_evaluation_labels_must_match_a_corpus_passage():
    chunks = [type("Chunk", (), {"chunk_id": "one", "text": "known text"})()]

    try:
        _evaluate._relevant_chunk_ids(chunks, ["missing"], "question")
    except ValueError as error:
        assert "question" in str(error)
    else:
        raise AssertionError("missing labels should be rejected")


def test_bundled_labels_match_the_actual_chunked_corpus():
    corpus = (_MODULE_PATH.parents[1] / "data/examples/rag_intro.md").read_text(encoding="utf-8")
    pieces = _evaluate.chunk_pages([_evaluate.TextPage(corpus)], max_chars=250, overlap=40)
    chunks = [_evaluate.Chunk(str(index), "sample", "rag_intro.md", text, page)
              for index, (text, page) in enumerate(pieces)]
    examples = _evaluate._load_examples()
    assert any(not example["answerable"] for example in examples)
    assert any(len(example["relevant_snippets"]) > 1 for example in examples)
    for example in examples:
        relevant = _evaluate._relevant_chunk_ids(
            chunks, example["relevant_snippets"], example["question"]
        )
        assert bool(relevant) == example["answerable"]
