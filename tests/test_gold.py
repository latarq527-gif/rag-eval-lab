"""The gold set must stay honest: every label has to exist in the corpus."""

from __future__ import annotations

import json
from pathlib import Path

from rag_eval_lab.corpus import load_corpus

ROOT = Path(__file__).resolve().parents[1]


def _pages() -> dict[str, str]:
    pages: dict[str, str] = {}
    for chunk in load_corpus(ROOT / "data" / "corpus"):
        pages[chunk.page] = pages.get(chunk.page, "") + "\n" + chunk.heading + "\n" + chunk.text
    return pages


def _questions() -> list[dict]:
    raw = (ROOT / "data" / "gold" / "questions.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def test_every_answerable_question_points_at_a_real_page():
    pages = _pages()
    for question in _questions():
        if question["answerable"]:
            assert question["gold_page"] in pages, f"{question['id']} points at a missing page"


def test_every_fact_is_stated_on_its_gold_page():
    pages = _pages()
    for question in _questions():
        if not question["answerable"]:
            continue
        page_text = pages[question["gold_page"]].lower()
        for fact in question["facts"]:
            assert fact.lower() in page_text, f"{question['id']}: fact {fact!r} is not on {question['gold_page']}"


def test_unanswerable_questions_have_no_gold_page():
    for question in _questions():
        if not question["answerable"]:
            assert question["gold_page"] == ""
            assert question["facts"] == []
