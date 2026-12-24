"""Answer generators.

``ExtractiveGenerator`` is the default and needs no model: it selects the
sentences from the retrieved chunks that best cover the question, and cites the
chunk ids it used. It abstains when no retrieved chunk shares a content word with
the question. Because it is deterministic, the answer-quality numbers in the
reports can be reproduced by anyone, offline.

``OpenAICompatibleGenerator`` asks a real model with a citation-only prompt. It is
used for the small judged sample in the reports, not for the full sweep.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx

from .retrievers import Scored, tokenize

SENTENCE = re.compile(r"(?<=[.!?])\s+")
ABSTAIN = "Insufficient evidence in the retrieved documentation."


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    provider: str = "extractive"
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class Generator(Protocol):
    name: str

    def answer(self, question: str, retrieved: list[Scored]) -> Answer: ...


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, max_sentences: int = 3, min_length: int = 40) -> None:
        self.max_sentences = max_sentences
        self.min_length = min_length

    def answer(self, question: str, retrieved: list[Scored]) -> Answer:
        terms = set(tokenize(question))
        scored_sentences: list[tuple[float, str, str]] = []
        for item in retrieved:
            for sentence in SENTENCE.split(item.chunk.text):
                sentence = sentence.strip()
                if len(sentence) < self.min_length:
                    continue
                overlap = len(terms & set(tokenize(sentence)))
                if overlap:
                    scored_sentences.append((overlap, sentence, item.chunk.chunk_id))
        if not scored_sentences:
            return Answer(text=ABSTAIN, citations=[], provider=self.name)
        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        chosen = scored_sentences[: self.max_sentences]
        citations = sorted({chunk_id for _, _, chunk_id in chosen})
        text = " ".join(sentence for _, sentence, _ in chosen)
        return Answer(text=text, citations=citations, provider=self.name)


PROMPT = """Answer the question using only the numbered context. Cite the numbers you used in square brackets.
If the context does not contain the answer, reply exactly: Insufficient evidence in the retrieved documentation.

Context:
{context}

Question: {question}
"""


class OpenAICompatibleGenerator:
    name = "openai-compatible"

    def __init__(self, base_url: str, api_key: str = "", model: str = "openai-fast", timeout_s: float = 60.0) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s

    def answer(self, question: str, retrieved: list[Scored]) -> Answer:
        context = "\n\n".join(
            f"[{index}] ({item.chunk.chunk_id}) {item.chunk.heading}\n{item.chunk.text[:1200]}"
            for index, item in enumerate(retrieved, start=1)
        )
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": PROMPT.format(context=context, question=question)}],
            "temperature": 0.0,
            "max_tokens": 300,
        }
        started = time.perf_counter()
        with httpx.Client(timeout=self.timeout_s) as client:
            response = client.post(self.base_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
        elapsed_ms = (time.perf_counter() - started) * 1000
        text = (data["choices"][0]["message"]["content"] or "").strip()
        cited = [
            retrieved[int(index) - 1].chunk.chunk_id
            for index in re.findall(r"\[(\d+)\]", text)
            if 1 <= int(index) <= len(retrieved)
        ]
        usage = data.get("usage") or {}
        return Answer(
            text=text,
            citations=sorted(set(cited)),
            provider=self.name,
            latency_ms=round(elapsed_ms, 3),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
        )


def build_generator(settings) -> Generator:
    if settings.provider == "extractive":
        return ExtractiveGenerator()
    return OpenAICompatibleGenerator(
        settings.upstream_base_url,
        settings.upstream_api_key,
        settings.model,
        settings.request_timeout_s,
    )
