from __future__ import annotations

from pathlib import Path

from rag_eval_lab.corpus import load_corpus, split_sections


def test_sections_follow_headings():
    md = "# Title { #title }\n\nIntro text.\n\n## Section\n\nBody of the section.\n"
    sections = split_sections(md)
    assert sections[0][0] == "Title"
    assert "Intro text." in sections[0][1]
    assert sections[1][0] == "Title > Section"
    assert "Body of the section." in sections[1][1]


def test_code_fences_do_not_start_sections():
    md = "# T\n\n```python\n# not a heading\nprint(1)\n```\n\nAfter.\n"
    sections = split_sections(md)
    assert len(sections) == 1
    assert "# not a heading" in sections[0][1]


def test_included_source_markers_are_replaced():
    md = "# T\n\n{* ../../docs_src/x.py *}\n"
    body = split_sections(md)[0][1]
    assert "code sample" in body
    assert "{*" not in body


def test_load_corpus_reads_markdown_files(tmp_path: Path):
    (tmp_path / "a__b.md").write_text("# Heading\n\nSome text about tokens.\n", encoding="utf-8")
    (tmp_path / "_skip.md").write_text("# Skipped\n\nnope\n", encoding="utf-8")
    chunks = load_corpus(tmp_path, max_chars=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].source == "a/b.md"
    assert chunks[0].heading == "Heading"


def test_long_sections_are_windowed(tmp_path: Path):
    (tmp_path / "long.md").write_text("# H\n\n" + ("word " * 400), encoding="utf-8")
    chunks = load_corpus(tmp_path, max_chars=300, overlap=40)
    assert len(chunks) > 1
    assert all(len(chunk.text) <= 300 for chunk in chunks)
