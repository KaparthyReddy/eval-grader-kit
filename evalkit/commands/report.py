from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..grading import load_grades, summarize
from ..report import build_report, model_table


def register(sub) -> None:
    p = sub.add_parser("report", help="aggregate grades into a markdown report")
    p.add_argument("paths", nargs="+", help="grade JSONL files or directories")
    p.add_argument("--agreement", help="agreement JSON from `evalkit agreement --out` to include")
    p.add_argument("-o", "--output", default="report.md")
    p.add_argument("--seed", type=int, default=0, help="bootstrap seed (default 0)")
    p.set_defaults(func=report)


def report(args: argparse.Namespace) -> int:
    grades = load_grades(args.paths)
    agreement = json.loads(Path(args.agreement).read_text(encoding="utf-8")) if args.agreement else None
    Path(args.output).write_text(build_report(grades, agreement, seed=args.seed), encoding="utf-8")
    print(model_table(summarize(grades, seed=args.seed)))
    print(f"\nReport written to {args.output}")
    return 0
