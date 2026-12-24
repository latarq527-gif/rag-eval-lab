.PHONY: install fetch eval gate test lint fmt clean

install:
	pip install -r requirements-dev.txt

fetch:
	python scripts/fetch_corpus.py --dest data/corpus

eval:
	python -m rag_eval_lab.cli eval --retriever bm25 --out reports/eval-bm25-extractive.json
	python -m rag_eval_lab.cli eval --retriever tfidf --out reports/eval-tfidf-extractive.json
	python -m rag_eval_lab.cli eval --retriever hybrid --out reports/eval-hybrid-extractive.json

gate:
	python -m rag_eval_lab.cli gate --report reports/eval-hybrid-extractive.json

test:
	pytest -q

lint:
	ruff check rag_eval_lab tests scripts

fmt:
	ruff format rag_eval_lab tests scripts
	ruff check --fix rag_eval_lab tests scripts

clean:
	rm -rf .pytest_cache .ruff_cache **/__pycache__
