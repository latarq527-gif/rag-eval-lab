from __future__ import annotations

from rag_eval_lab.corpus import Chunk
from rag_eval_lab.metrics import check_answer, ndcg_at_k, recall_at_k, reciprocal_rank
from rag_eval_lab.retrievers import Scored


def _ranked(pages: list[str]) -> list[Scored]:
    return [Scored(Chunk(f"c{i}", page, "h", "text", i), 1.0 - i * 0.1) for i, page in enumerate(pages)]


def test_recall_at_k_counts_page_hits():
    ranked = _ranked(["a.md", "b.md", "c.md"])
    assert recall_at_k(ranked, "a.md", 1) == 1.0
    assert recall_at_k(ranked, "c.md", 1) == 0.0
    assert recall_at_k(ranked, "c.md", 3) == 1.0


def test_reciprocal_rank_uses_first_hit():
    assert reciprocal_rank(_ranked(["a.md", "b.md"]), "b.md") == 0.5
    assert reciprocal_rank(_ranked(["a.md"]), "z.md") == 0.0


def test_ndcg_rewards_higher_positions():
    assert ndcg_at_k(_ranked(["a.md", "b.md"]), "a.md", 2) > ndcg_at_k(_ranked(["b.md", "a.md"]), "a.md", 2)


def test_check_answer_detects_abstention():
    check = check_answer("Insufficient evidence in the retrieved documentation.", ["x"], [], set())
    assert check.answered is False


def test_check_answer_requires_citations_from_the_retrieved_set():
    check = check_answer("Use Depends to declare it.", ["depends"], ["c1"], {"c1"})
    assert check.grounded is True
    assert check.contains_facts is True
    invented = check_answer("Use Depends.", ["depends"], ["c9"], {"c1"})
    assert invented.grounded is False


def test_check_answer_reports_missing_facts():
    check = check_answer("Something else entirely.", ["middleware"], ["c1"], {"c1"})
    assert check.contains_facts is False
