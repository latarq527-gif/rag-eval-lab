"""Retrieval and answer metrics.

Retrieval is scored at the page level: a hit means the gold page appears among the
top-k chunks. Answer quality is scored deterministically from the answer text and
its citations, so the numbers do not depend on a judge model being available.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from .retrievers import Scored


def recall_at_k(ranked: list[Scored], gold_page: str, k: int) -> float:
    pages = [s.chunk.page for s in ranked[:k]]
    return 1.0 if gold_page in pages else 0.0


def reciprocal_rank(ranked: list[Scored], gold_page: str) -> float:
    for rank, scored in enumerate(ranked, start=1):
        if scored.chunk.page == gold_page:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: list[Scored], gold_page: str, k: int) -> float:
    gains = [1.0 if s.chunk.page == gold_page else 0.0 for s in ranked[:k]]
    dcg = sum(gain / math.log2(index + 2) for index, gain in enumerate(gains))
    return dcg


NORMALIZE = re.compile(r"[^a-z0-9 ]+")


def normalize(text: str) -> str:
    return NORMALIZE.sub(" ", text.lower()).strip()


@dataclass
class AnswerCheck:
    answered: bool
    grounded: bool
    contains_facts: bool
    cited_chunks: list[str]


def check_answer(answer: str, facts: list[str], cited_chunks: list[str], retrieved_ids: set[str]) -> AnswerCheck:
    """Deterministic answer checks.

    * ``answered``       - the model did not abstain.
    * ``grounded``       - every cited chunk id exists in the retrieved set.
    * ``contains_facts`` - every required fact string appears in the answer.
    """
    normalized = normalize(answer)
    abstained = any(
        marker in normalized
        for marker in ("insufficient evidence", "not enough information", "i don t know", "cannot answer")
    )
    grounded = bool(cited_chunks) and all(chunk in retrieved_ids for chunk in cited_chunks)
    contains = all(normalize(fact) in normalized for fact in facts) if facts else False
    return AnswerCheck(
        answered=not abstained,
        grounded=grounded,
        contains_facts=contains,
        cited_chunks=cited_chunks,
    )
