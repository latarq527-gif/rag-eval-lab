from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from rag_eval_lab.config import Settings
from rag_eval_lab.corpus import load_corpus
from rag_eval_lab.evaluate import evaluate_question, run, summarize
from rag_eval_lab.generator import ExtractiveGenerator
from rag_eval_lab.retrievers import build_retriever


def _settings(tmp_path: Path) -> Settings:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "middleware.md").write_text(
        "# Middleware\n\nAdd middleware with app.add_middleware to measure request duration.\n", encoding="utf-8"
    )
    (corpus / "cors.md").write_text("# CORS\n\nAllow origins with the CORSMiddleware class.\n", encoding="utf-8")
    gold = tmp_path / "gold.jsonl"
    rows = [
        {
            "id": "q1",
            "question": "how do I add middleware to measure duration",
            "gold_page": "middleware.md",
            "facts": ["add_middleware"],
            "answerable": True,
        },
        {"id": "q2", "question": "how do I shard mongodb", "gold_page": "", "facts": [], "answerable": False},
    ]
    gold.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return replace(Settings(), corpus_dir=corpus, gold_path=gold, chunk_max_chars=400, chunk_overlap_chars=50)


def test_run_produces_summary_and_rows(tmp_path):
    settings = _settings(tmp_path)
    report = run(settings, "hybrid", ExtractiveGenerator(), tmp_path / "report.json")
    assert report["corpus"]["pages"] == 2
    assert report["summary"]["questions"] == 2
    assert report["summary"]["answerable_questions"] == 1
    assert (tmp_path / "report.json").exists()


def test_answerable_question_is_retrieved_and_grounded(tmp_path):
    settings = _settings(tmp_path)
    retriever = build_retriever("bm25", load_corpus(settings.corpus_dir))
    result = evaluate_question(
        {
            "id": "q1",
            "question": "add middleware to measure duration",
            "gold_page": "middleware.md",
            "facts": ["add_middleware"],
            "answerable": True,
        },
        retriever,
        ExtractiveGenerator(),
        top_k=2,
    )
    assert result.recall_at_1 == 1.0
    assert result.grounded is True


def test_summary_handles_empty_results():
    summary = summarize([], "bm25", "extractive")
    assert summary["answers"]["abstention_on_unanswerable_pct"] == 0.0
    assert summary["retrieval"]["recall_at_5_pct"] == 0.0
