from __future__ import annotations

from rag_eval_lab.corpus import Chunk
from rag_eval_lab.generator import ABSTAIN, ExtractiveGenerator
from rag_eval_lab.retrievers import Scored

CHUNKS = [
    Scored(
        Chunk(
            "c1",
            "a.md",
            "Middleware",
            "Add middleware to measure request duration. This sentence is long enough to be selected.",
            0,
        ),
        1.0,
    ),
    Scored(Chunk("c2", "b.md", "Caching", "Cache responses to avoid repeated upstream calls and reduce cost.", 1), 0.5),
]


def test_extractive_answer_cites_chunks_it_used():
    answer = ExtractiveGenerator().answer("how do I measure request duration with middleware", CHUNKS)
    assert answer.citations == ["c1"]
    assert "middleware" in answer.text.lower()


def test_extractive_abstains_when_nothing_overlaps():
    answer = ExtractiveGenerator().answer("kubernetes autoscaler configuration", CHUNKS)
    assert answer.text == ABSTAIN
    assert answer.citations == []


def test_extractive_respects_sentence_limit():
    answer = ExtractiveGenerator(max_sentences=1).answer("middleware cache request cost", CHUNKS)
    assert answer.text.count(".") <= 1
