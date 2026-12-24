"""Evaluation loop: retrieve, answer, score, aggregate."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .corpus import load_corpus
from .generator import Answer, Generator
from .metrics import check_answer, ndcg_at_k, recall_at_k, reciprocal_rank
from .retrievers import Retriever, build_retriever


@dataclass
class QuestionResult:
    id: str
    question: str
    answerable: bool
    gold_page: str
    retrieved_pages: list[str]
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    reciprocal_rank: float
    ndcg_at_5: float
    answered: bool
    grounded: bool
    contains_facts: bool
    citations: list[str]
    latency_ms: float
    answer: str


def load_questions(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_question(
    question: dict[str, Any], retriever: Retriever, generator: Generator, top_k: int
) -> QuestionResult:
    started = time.perf_counter()
    retrieved = retriever.search(question["question"], k=top_k)
    answer: Answer = generator.answer(question["question"], retrieved)
    latency_ms = round((time.perf_counter() - started) * 1000, 3)
    retrieved_ids = {item.chunk.chunk_id for item in retrieved}
    check = check_answer(answer.text, question.get("facts", []), answer.citations, retrieved_ids)
    answerable = bool(question["answerable"])
    return QuestionResult(
        id=question["id"],
        question=question["question"],
        answerable=answerable,
        gold_page=question["gold_page"],
        retrieved_pages=[item.chunk.page for item in retrieved],
        recall_at_1=recall_at_k(retrieved, question["gold_page"], 1) if answerable else 0.0,
        recall_at_3=recall_at_k(retrieved, question["gold_page"], 3) if answerable else 0.0,
        recall_at_5=recall_at_k(retrieved, question["gold_page"], 5) if answerable else 0.0,
        reciprocal_rank=reciprocal_rank(retrieved, question["gold_page"]) if answerable else 0.0,
        ndcg_at_5=ndcg_at_k(retrieved, question["gold_page"], 5) if answerable else 0.0,
        answered=check.answered,
        grounded=check.grounded,
        contains_facts=check.contains_facts,
        citations=check.cited_chunks,
        latency_ms=latency_ms,
        answer=answer.text[:600],
    )


def summarize(results: list[QuestionResult], retriever_name: str, generator_name: str) -> dict[str, Any]:
    answerable = [r for r in results if r.answerable]
    unanswerable = [r for r in results if not r.answerable]
    latencies = sorted(r.latency_ms for r in results)

    def mean(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    def pct(values: list[float]) -> float:
        return round(100 * sum(values) / len(values), 1) if values else 0.0

    return {
        "retriever": retriever_name,
        "generator": generator_name,
        "questions": len(results),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "retrieval": {
            "recall_at_1_pct": pct([r.recall_at_1 for r in answerable]),
            "recall_at_3_pct": pct([r.recall_at_3 for r in answerable]),
            "recall_at_5_pct": pct([r.recall_at_5 for r in answerable]),
            "mrr": mean([r.reciprocal_rank for r in answerable]),
            "ndcg_at_5": mean([r.ndcg_at_5 for r in answerable]),
        },
        "answers": {
            "answered_pct": pct([1.0 if r.answered else 0.0 for r in answerable]),
            "grounded_pct": pct([1.0 if r.grounded else 0.0 for r in answerable]),
            "fact_coverage_pct": pct([1.0 if r.contains_facts else 0.0 for r in answerable]),
            "abstention_on_unanswerable_pct": pct([0.0 if r.answered else 1.0 for r in unanswerable]),
        },
        "latency_ms": {
            "mean": mean(latencies),
            "p50": latencies[len(latencies) // 2] if latencies else 0.0,
            "p95": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))] if latencies else 0.0,
            "max": latencies[-1] if latencies else 0.0,
        },
    }


def run(settings, retriever_name: str, generator: Generator, out_path: Path | None = None) -> dict[str, Any]:
    chunks = load_corpus(settings.corpus_dir, settings.chunk_max_chars, settings.chunk_overlap_chars)
    retriever = build_retriever(retriever_name, chunks)
    questions = load_questions(settings.gold_path)
    results = [evaluate_question(q, retriever, generator, settings.top_k) for q in questions]
    report = {
        "corpus": {
            "pages": len({c.page for c in chunks}),
            "chunks": len(chunks),
            "chunk_max_chars": settings.chunk_max_chars,
            "chunk_overlap_chars": settings.chunk_overlap_chars,
            "top_k": settings.top_k,
        },
        "summary": summarize(results, retriever_name, generator.name),
        "results": [asdict(r) for r in results],
    }
    if out_path:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
