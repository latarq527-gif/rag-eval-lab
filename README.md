# rag-eval-lab

[![CI](https://github.com/latarq527-gif/rag-eval-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/latarq527-gif/rag-eval-lab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A retrieval-augmented QA system with the part most projects skip: **a measured
evaluation suite and a CI gate that fails when quality drops.**

The corpus is 159 pages of the FastAPI documentation (MIT). The gold set is 29
answerable questions and 6 unanswerable ones, each labelled with the page that
answers it. Three retrievers run over the same chunks, and every number below is
produced by `make eval` on this machine, with the raw reports committed under
`reports/`.

## What is measured

| Layer | Metrics | How it is scored |
| --- | --- | --- |
| Retrieval | recall@1, recall@3, recall@5, MRR, nDCG@5 | Page-level hit against the gold page |
| Answers | answered, grounded, fact coverage | Deterministic checks: citations must come from the retrieved set, and every required fact string must appear |
| Refusal | abstention on unanswerable questions | 6 questions with no answer anywhere in the corpus |
| Cost | latency p50/p95/max | Wall clock per question, measured by the harness |

Nothing in the default path calls an LLM, so the suite is reproducible offline and
takes about 2 seconds. An `openai-compatible` generator is wired in for a judged
sample against a real model.

## Measured results

35 questions, 2,892 chunks from 159 pages, top-k = 5, extractive reader,
`python -m rag_eval_lab.cli eval --retriever <name>`:

| Retriever | recall@1 | recall@3 | recall@5 | MRR | nDCG@5 | latency p50 |
| --- | --- | --- | --- | --- | --- | --- |
| BM25 (k1=1.5, b=0.75) | 51.7% | 72.4% | 82.8% | 0.622 | 1.416 | 1.73 ms |
| TF-IDF + cosine | **62.1%** | 79.3% | **86.2%** | **0.713** | 1.445 | 2.53 ms |
| Hybrid (RRF of both) | 55.2% | 79.3% | **86.2%** | 0.676 | **1.452** | 4.47 ms |

Answer-side checks on the same runs:

| Check | BM25 | TF-IDF | Hybrid |
| --- | --- | --- | --- |
| Answers grounded in a retrieved chunk | 100% | 100% | 100% |
| Required facts present in the answer | 75.9% | 72.4% | 72.4% |
| Abstains on the 6 unanswerable questions | 0% | 0% | 0% |

What the numbers say:

- **The lexical baseline is not a straw man.** BM25 already reaches 82.8% recall@5,
  because documentation questions reuse the documentation's own vocabulary.
- **TF-IDF wins on precision, fusion wins on ordering.** Fusion ties TF-IDF at
  recall@5 but has the best nDCG@5, which is what a reader with a context budget
  cares about. Adding a dense arm means implementing `search()`; the harness does
  not change.
- **The abstention column is a real failure.** The extractive reader has no
  relevance threshold: every question shares a word with some chunk, so it always
  answers. That is the behaviour that makes a RAG system dangerous in production,
  and it is the first roadmap item.

## Architecture

![Architecture](docs/architecture.svg)

```
corpus.py      load + heading-aware chunking (chunks never cross a heading, ids are stable)
retrievers.py  BM25 | TF-IDF | hybrid RRF behind one Protocol
generator.py   extractive reader (default) | OpenAI-compatible generator
metrics.py     recall@k, MRR, nDCG, citation grounding, fact coverage
evaluate.py    retrieve -> answer -> score -> aggregate -> JSON report
cli.py         eval | gate
```

Reports are plain JSON: a summary block plus one row per question with the
retrieved pages and the answer text, so a regression can be read without re-running
anything.

## Quickstart

```bash
git clone https://github.com/latarq527-gif/rag-eval-lab.git
cd rag-eval-lab
python -m venv .venv && source .venv/bin/activate
make install
make eval     # all three retrievers, writes reports/
make gate     # fails if recall@5 < 80% or grounded < 80%
```

Against a real model instead of the extractive reader:

```bash
export RAG_PROVIDER=openai-compatible
export RAG_UPSTREAM_BASE_URL=https://your-endpoint/v1/chat/completions
export RAG_UPSTREAM_API_KEY=...      # env only, never committed
export RAG_MODEL=your-model
python -m rag_eval_lab.cli eval --retriever hybrid
```

## The gold set

`data/gold/questions.jsonl`, one object per line:

```json
{"id": "q10", "question": "How do you enable Cross-Origin Resource Sharing?", "gold_page": "tutorial/cors.md", "facts": ["CORSMiddleware"], "answerable": true}
```

Every `fact` string is verified to appear in its `gold_page`, and the test suite
fails if a label points at a page that does not exist or at a fact the page never
states. The 6 unanswerable questions (cloud pricing, Celery, MongoDB sharding,
Lambda sizing, Kubernetes HPA, throughput guarantees) measure refusal, and the
corpus genuinely does not answer them.

## Corpus

`scripts/fetch_corpus.py` downloads the English Markdown of the FastAPI docs from
the upstream repository (MIT, see `data/corpus/NOTICE.md`). The files are committed
so the evaluation runs without network access.

## Tests and CI

```bash
make test    # 26 tests
make lint    # ruff
```

CI runs lint, format check and tests on Python 3.11 and 3.12, then runs the full
evaluation on the hybrid retriever and applies the quality gate. A change that
drops recall@5 below 80% fails the build.

## Known limitations

- **No abstention threshold** (measured: 0% refusal on unanswerable questions).
  Fixing it needs a calibrated relevance floor and a decision about the
  precision/recall trade-off, which is why it is a roadmap item, not a one-liner.
- **Lexical retrievers only.** No embeddings yet.
- **Small gold set.** 35 questions catches regressions, not tight confidence
  intervals; per-question rows are in the reports so the variance is visible.
- **Answer quality is scored by string checks**: precise but literal, so a correct
  answer in different words counts as a fact-coverage miss. A judged sample is the
  complement, not a replacement.

## Roadmap

- Calibrated abstention: tune a relevance floor on a held-out slice, report the
  precision/recall curve for refusal.
- Dense retrieval arm plus a cross-encoder reranker, measured by the same harness.
- Judged answer sample with an LLM, reporting agreement with the deterministic
  checks.
- Grow the gold set to 100 questions across three documentation corpora.

## License

MIT — see [LICENSE](LICENSE). The corpus keeps its own license (MIT, FastAPI).
