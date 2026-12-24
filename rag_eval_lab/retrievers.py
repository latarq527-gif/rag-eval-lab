"""Retrievers, all over the same chunk list so their rankings are comparable.

* ``BM25Retriever`` - Okapi BM25 (k1=1.5, b=0.75), lexical baseline.
* ``TfidfRetriever`` - TF-IDF vectors with cosine similarity, a second lexical view.
* ``HybridRetriever`` - reciprocal rank fusion of the two, the production default.

Every retriever exposes ``search(query, k) -> list[Scored]``. Nothing here calls a
model, so retrieval numbers are exactly reproducible on any machine.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from .corpus import Chunk

TOKEN = re.compile(r"[a-z0-9_]+")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "to",
        "was",
        "we",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    ]
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if len(t) > 1 and t not in STOPWORDS]


@dataclass(frozen=True)
class Scored:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int = 5) -> list[Scored]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(c.heading + " " + c.text) for c in chunks]
        self.doc_len = [len(t) for t in self.tokens]
        self.avg_len = sum(self.doc_len) / max(len(self.doc_len), 1)
        self.tf = [Counter(t) for t in self.tokens]
        df: Counter[str] = Counter()
        for tokens in self.tokens:
            df.update(set(tokens))
        n = len(chunks)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, query: str, k: int = 5) -> list[Scored]:
        terms = tokenize(query)
        scored: list[Scored] = []
        for index, tf in enumerate(self.tf):
            score = 0.0
            length = self.doc_len[index]
            for term in terms:
                freq = tf.get(term)
                if not freq:
                    continue
                idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += idf * freq * (self.k1 + 1) / denom
            if score > 0:
                scored.append(Scored(self.chunks[index], score))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:k]


class TfidfRetriever:
    name = "tfidf"

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.tokens = [tokenize(c.heading + " " + c.text) for c in chunks]
        df: Counter[str] = Counter()
        for tokens in self.tokens:
            df.update(set(tokens))
        n = len(chunks)
        self.idf = {term: math.log((1 + n) / (1 + freq)) + 1 for term, freq in df.items()}
        self.vectors = [self._vector(tokens) for tokens in self.tokens]
        self.norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0 for vec in self.vectors]

    def _vector(self, tokens: list[str]) -> dict[str, float]:
        counts = Counter(tokens)
        return {term: count * self.idf.get(term, 0.0) for term, count in counts.items()}

    def search(self, query: str, k: int = 5) -> list[Scored]:
        query_vector = self._vector(tokenize(query))
        query_norm = math.sqrt(sum(v * v for v in query_vector.values())) or 1.0
        scored: list[Scored] = []
        for index, vector in enumerate(self.vectors):
            overlap = sum(weight * vector.get(term, 0.0) for term, weight in query_vector.items())
            if overlap <= 0:
                continue
            scored.append(Scored(self.chunks[index], overlap / (query_norm * self.norms[index])))
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:k]


class HybridRetriever:
    """Reciprocal rank fusion over the lexical retrievers (Cormack et al., 2009)."""

    name = "hybrid"

    def __init__(self, chunks: list[Chunk], k_rrf: int = 60, components: list[Retriever] | None = None) -> None:
        self.chunks = chunks
        self.k_rrf = k_rrf
        self.components = components or [BM25Retriever(chunks), TfidfRetriever(chunks)]

    def search(self, query: str, k: int = 5) -> list[Scored]:
        fused: dict[str, float] = {}
        by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        for retriever in self.components:
            for rank, scored in enumerate(retriever.search(query, k=max(k * 4, 20)), start=1):
                fused[scored.chunk.chunk_id] = fused.get(scored.chunk.chunk_id, 0.0) + 1.0 / (self.k_rrf + rank)
        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
        return [Scored(by_id[chunk_id], score) for chunk_id, score in ranked]


def build_retriever(name: str, chunks: list[Chunk]) -> Retriever:
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "tfidf":
        return TfidfRetriever(chunks)
    if name == "hybrid":
        return HybridRetriever(chunks)
    raise ValueError(f"unknown retriever: {name}")
