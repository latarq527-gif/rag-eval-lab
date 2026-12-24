"""Runtime configuration, environment variables only."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    corpus_dir: Path = Path("data/corpus")
    gold_path: Path = Path("data/gold/questions.jsonl")
    reports_dir: Path = Path("reports")
    chunk_max_chars: int = 900
    chunk_overlap_chars: int = 120
    top_k: int = 5
    provider: str = "extractive"
    upstream_base_url: str = "https://text.pollinations.ai/openai"
    upstream_api_key: str = ""
    model: str = "openai-fast"
    request_timeout_s: float = 60.0
    min_recall_at_5: float = 0.80
    min_grounded_rate: float = 0.80

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env
        return cls(
            corpus_dir=Path(e.get("RAG_CORPUS_DIR", "data/corpus")),
            gold_path=Path(e.get("RAG_GOLD_PATH", "data/gold/questions.jsonl")),
            reports_dir=Path(e.get("RAG_REPORTS_DIR", "reports")),
            chunk_max_chars=int(e.get("RAG_CHUNK_MAX_CHARS", 900)),
            chunk_overlap_chars=int(e.get("RAG_CHUNK_OVERLAP_CHARS", 120)),
            top_k=int(e.get("RAG_TOP_K", 5)),
            provider=e.get("RAG_PROVIDER", "extractive"),
            upstream_base_url=e.get("RAG_UPSTREAM_BASE_URL", "https://text.pollinations.ai/openai"),
            upstream_api_key=e.get("RAG_UPSTREAM_API_KEY", ""),
            model=e.get("RAG_MODEL", "openai-fast"),
            request_timeout_s=float(e.get("RAG_REQUEST_TIMEOUT_S", 60)),
            min_recall_at_5=float(e.get("RAG_MIN_RECALL_AT_5", 0.80)),
            min_grounded_rate=float(e.get("RAG_MIN_GROUNDED_RATE", 0.80)),
        )
