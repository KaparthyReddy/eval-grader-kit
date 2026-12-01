from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..backends import GenerationParams, get_backend
from ..grading import GradingContext, compute_agreement
from ..harness import load_dataset, load_responses
from ..paths import expand_jsonl_paths
from ..report import agreement_section


def register(sub) -> None:
    p = sub.add_parser("agreement", help="validate an LLM judge against programmatic gold labels")
    p.add_argument("--dataset", required=True, nargs="+", help="dataset JSONL file(s) with programmatic graders")
    p.add_argument("--responses", required=True, nargs="+", help="responses JSONL file(s) or directories")
    p.add_argument("--judge", required=True, help="judge backend, e.g. ollama:llama3.1:8b")
    p.add_argument("--judge-host", help="Ollama host for the judge")
    p.add_argument("--judge-timeout", type=float, default=180.0)
    p.add_argument(
        "--negatives",
        action="store_true",
        help="also test swapped (mostly wrong) answers, so the judge is checked on rejecting as well as accepting",
    )
    p.add_argument("--max-disagreements", type=int, default=20)
    p.add_argument("--out", help="write the agreement report as JSON (for `evalkit report --agreement`)")
    p.set_defaults(func=agreement)


def agreement(args: argparse.Namespace) -> int:
    items, seen = [], set()
    for path in args.dataset:
        for item in load_dataset(path):
            if item.id in seen:
                raise ValueError(f"duplicate item id {item.id!r} across the given datasets")
            seen.add(item.id)
            items.append(item)

    responses = []
    for path in expand_jsonl_paths(args.responses):
        responses.extend(load_responses(path))
    if not responses:
        raise ValueError("no responses found")

    judge = get_backend(args.judge, host=args.judge_host)
    ctx = GradingContext(
        judge=judge,
        judge_params=GenerationParams(temperature=0.0, seed=0, timeout=args.judge_timeout, json_mode=True),
    )

    def show(n: int, total: int) -> None:
        print(f"\rjudging {n}/{total}", end="", flush=True)

    report = compute_agreement(
        items, responses, ctx, negatives=args.negatives, max_disagreements=args.max_disagreements, progress=show
    )
    print()
    print(agreement_section(report.to_dict()))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(f"\nAgreement report written to {out}")
    return 0
