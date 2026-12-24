"""Command line entry point: ``python -m rag_eval_lab.cli <command>``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings
from .evaluate import run
from .generator import build_generator


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    generator = build_generator(settings)
    out = Path(args.out) if args.out else settings.reports_dir / f"eval-{args.retriever}-{generator.name}.json"
    report = run(settings, args.retriever, generator, out)
    print(json.dumps(report["summary"], indent=2))
    print(f"report written to {out}")
    return 0


def cmd_gate(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    summary = report["summary"]
    recall = summary["retrieval"]["recall_at_5_pct"] / 100
    grounded = summary["answers"]["grounded_pct"] / 100
    failures = []
    if recall < settings.min_recall_at_5:
        failures.append(f"recall@5 {recall:.2%} < required {settings.min_recall_at_5:.0%}")
    if grounded < settings.min_grounded_rate:
        failures.append(f"grounded rate {grounded:.2%} < required {settings.min_grounded_rate:.0%}")
    if failures:
        print("quality gate failed: " + "; ".join(failures), file=sys.stderr)
        return 1
    print(f"quality gate passed: recall@5 {recall:.1%}, grounded {grounded:.1%}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag_eval_lab")
    sub = parser.add_subparsers(dest="command", required=True)

    evaluate = sub.add_parser("eval", help="run the evaluation suite")
    evaluate.add_argument("--retriever", choices=["bm25", "tfidf", "hybrid"], default="hybrid")
    evaluate.add_argument("--out", default="")
    evaluate.set_defaults(func=cmd_eval)

    gate = sub.add_parser("gate", help="fail if a report is below the quality floor")
    gate.add_argument("--report", required=True)
    gate.set_defaults(func=cmd_gate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
