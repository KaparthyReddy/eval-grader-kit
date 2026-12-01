from __future__ import annotations

import argparse
import sys
from pathlib import Path

from ..backends import GenerationParams, get_backend
from ..grading import GradingContext, grade_responses
from ..grading.aggregate import summarize
from ..grading.base import UNKNOWN_ITEM
from ..harness import load_dataset, load_responses
from ..io import write_jsonl
from ..paths import expand_jsonl_paths
from ..report import model_table


def register(sub) -> None:
    p = sub.add_parser("grade", help="grade saved responses with programmatic graders and an optional LLM judge")
    p.add_argument("--dataset", required=True, help="dataset JSONL the responses answer")
    p.add_argument("--responses", required=True, nargs="+", help="responses JSONL file(s) or directories")
    p.add_argument("--out", required=True, help="grades JSONL to write")
    p.add_argument("--judge", help="backend for the LLM judge, e.g. ollama:llama3.1:8b")
    p.add_argument("--judge-host", help="Ollama host for the judge")
    p.add_argument("--judge-timeout", type=float, default=180.0)
    p.add_argument("--model", help="only grade responses whose model name contains this text")
    p.set_defaults(func=grade)


def grade(args: argparse.Namespace) -> int:
    items = load_dataset(args.dataset)
    responses = []
    for path in expand_jsonl_paths(args.responses):
        responses.extend(load_responses(path))
    if args.model:
        responses = [r for r in responses if args.model in r.model]
    if not responses:
        raise ValueError("no responses to grade (check --responses and --model)")

    needs_judge = any(spec.get("type") == "judge" for item in items for spec in item.grading)
    judge = get_backend(args.judge, host=args.judge_host) if args.judge else None
    if needs_judge and judge is None:
        raise ValueError("this dataset has items graded by an LLM judge; pass --judge ollama:<model>")
    if judge is not None and any(r.model == judge.name for r in responses):
        print(
            f"warning: judge {judge.name!r} also produced some of these responses (possible self-preference bias)",
            file=sys.stderr,
        )

    ctx = GradingContext(
        judge=judge,
        judge_params=GenerationParams(temperature=0.0, seed=0, timeout=args.judge_timeout, json_mode=True),
    )

    def show(n: int, total: int, g) -> None:
        score = "-" if g.score is None else f"{g.score:.2f}"
        print(f"[{n:>3}/{total}] {g.status:<14} {g.item_id:<12} {g.model}  score={score}")

    grades = grade_responses(
        items, responses, ctx, dataset=Path(args.dataset).stem, progress=show if judge is not None else None
    )
    write_jsonl(args.out, [g.to_dict() for g in grades])

    unknown = sum(1 for g in grades if g.status == UNKNOWN_ITEM)
    if unknown:
        print(f"note: {unknown} response(s) matched no item in the dataset and were left ungraded")
    print(f"Graded {len(grades)} responses -> {args.out}\n")
    print(model_table(summarize(grades)))
    return 0
