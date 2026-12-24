from __future__ import annotations

from rag_eval_lab.corpus import Chunk
from rag_eval_lab.retrievers import BM25Retriever, HybridRetriever, TfidfRetriever, build_retriever, tokenize

CHUNKS = [
    Chunk("c1", "a.md", "Path params", "Declare a path parameter with a type annotation in the decorator.", 0),
    Chunk("c2", "b.md", "Query params", "Query parameters are function arguments that are not path parameters.", 1),
    Chunk("c3", "c.md", "Middleware", "Add middleware to measure request duration and log it.", 2),
]


def test_tokenize_drops_stopwords_and_short_tokens():
    assert tokenize("How do I add a middleware?") == ["add", "middleware"]


def test_bm25_ranks_the_matching_chunk_first():
    results = BM25Retriever(CHUNKS).search("middleware request duration", k=2)
    assert results[0].chunk.chunk_id == "c3"


def test_tfidf_ranks_the_matching_chunk_first():
    results = TfidfRetriever(CHUNKS).search("query parameters arguments", k=2)
    assert results[0].chunk.chunk_id == "c2"


def test_hybrid_returns_union_of_rankings():
    results = HybridRetriever(CHUNKS).search("path parameter decorator", k=3)
    assert results
    assert results[0].chunk.chunk_id == "c1"


def test_no_match_returns_empty_list():
    assert BM25Retriever(CHUNKS).search("kubernetes horizontal autoscaler", k=3) == []


def test_build_retriever_rejects_unknown_names():
    try:
        build_retriever("dense-magic", CHUNKS)
    except ValueError as exc:
        assert "dense-magic" in str(exc)
    else:
        raise AssertionError("expected ValueError")
