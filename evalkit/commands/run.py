from __future__ import annotations

import argparse

from ..backends import GenerationParams, get_backend
from ..harness import load_dataset, run_evaluation


def register(sub) -> None:
    p = sub.add_parser("run", help="run a model over a dataset and save its responses")
    p.add_argument("--dataset", required=True, help="dataset JSONL path")
    p.add_argument("--model", required=True, help="backend spec, e.g. ollama:llama3.2:3b (or 'mock' for a dry run)")
    p.add_argument("--out", required=True, help="responses JSONL path")
    p.add_argument("--host", help="Ollama host (default http://localhost:11434)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--system", help="optional system prompt")
    p.add_argument("--timeout", type=float, default=120.0, help="per-request timeout in seconds")
    p.add_argument("--samples", type=int, default=1, help="responses to generate per item")
    p.add_argument("--retries", type=int, default=2, help="retries per request on backend errors")
    p.add_argument("--tag", action="append", dest="tags", help="only run items with this tag (repeatable)")
    p.add_argument("--limit", type=int, help="only run the first N items")
    p.add_argument("--fresh", action="store_true", help="overwrite the output file instead of resuming")
    p.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    items = load_dataset(args.dataset, tags=args.tags, limit=args.limit)
    backend = get_backend(args.model, host=args.host)
    params = GenerationParams(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        system=args.system,
        timeout=args.timeout,
    )
    print(f"Running {backend.name} on {len(items)} items x {args.samples} sample(s) -> {args.out}")

    def show(done: int, total: int, r) -> None:
        if r.ok:
            text = " ".join(r.response.split())[:60]
            print(f"[{done:>3}/{total}] ok   {r.item_id:<14} {r.latency_s:>5.1f}s  {text}")
        else:
            print(f"[{done:>3}/{total}] ERR  {r.item_id:<14} {r.error}")

    summary = run_evaluation(
        items,
        backend,
        args.out,
        params,
        samples=args.samples,
        retries=args.retries,
        resume=not args.fresh,
        progress=show,
    )
    print(
        f"\nDone: {summary.generated} generated, {summary.skipped} skipped (already done), "
        f"{summary.errors} errors in {summary.elapsed_s:.1f}s"
    )
    if summary.errors:
        print("Some requests failed; rerun the same command to retry only those.")
        return 1
    return 0
