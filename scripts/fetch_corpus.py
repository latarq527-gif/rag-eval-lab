#!/usr/bin/env python3
"""Download the FastAPI documentation sources used as the corpus.

The corpus is the English Markdown of the FastAPI docs (MIT licensed, see
``data/corpus/NOTICE.md``). Fetching is a separate, reproducible step: the
evaluation never depends on the network, only on the files this script writes.

    python scripts/fetch_corpus.py --dest data/corpus
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

API = "https://api.github.com/repos/fastapi/fastapi/git/trees/master?recursive=1"
RAW = "https://raw.githubusercontent.com/fastapi/fastapi/master/"


def get(url: str, timeout: int = 30) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "rag-eval-lab/0.1"})
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return response.read()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default="data/corpus")
    parser.add_argument("--limit", type=int, default=0, help="stop after N files (0 = all)")
    args = parser.parse_args()

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)

    tree = json.loads(get(API))
    paths = sorted(
        item["path"]
        for item in tree.get("tree", [])
        if item["path"].startswith("docs/en/docs/") and item["path"].endswith(".md")
    )
    if args.limit:
        paths = paths[: args.limit]

    written = 0
    for path in paths:
        try:
            body = get(RAW + path)
        except Exception as exc:  # noqa: BLE001 - one bad page must not stop the fetch
            print(f"skip {path}: {exc}", file=sys.stderr)
            continue
        target = dest / path.replace("docs/en/docs/", "").replace("/", "__")
        target.write_bytes(body)
        written += 1

    print(f"wrote {written} files to {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
