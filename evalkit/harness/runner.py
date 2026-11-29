from __future__ import annotations

import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from ..backends import Backend, BackendError, GenerationParams
from ..io import append_jsonl, iter_jsonl
from ..schema import Item, Response

ProgressFn = Callable[[int, int, Response], None]


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    model: str
    total: int       # item x sample units requested
    generated: int   # produced during this invocation
    skipped: int     # already present in the output file (resume)
    errors: int      # generated units that ended in an error
    elapsed_s: float
    out_path: Path


def load_responses(path: str | Path) -> list[Response]:
    """Load responses from JSONL. If a (model, item, sample) appears more than once
    (e.g. an error that was retried on resume), the last record wins."""
    latest: dict[tuple[str, str, int], Response] = {}
    for lineno, record in iter_jsonl(path):
        try:
            r = Response.from_dict(record)
        except ValueError as e:
            raise ValueError(f"{path}:{lineno}: {e}") from e
        latest[(r.model, r.item_id, r.sample)] = r
    return list(latest.values())


def _generate_one(
    item: Item,
    sample: int,
    backend: Backend,
    params: GenerationParams,
    run_id: str,
    retries: int,
    backoff: float,
    sleep: Callable[[float], None],
) -> Response:
    sample_params = replace(params, seed=params.seed + sample) if params.seed is not None else params
    started = time.perf_counter()
    last_error = "unknown error"
    for attempt in range(retries + 1):
        try:
            gen = backend.generate(item.prompt, sample_params)
            return Response(
                item_id=item.id,
                response=gen.text,
                model=backend.name,
                run_id=run_id,
                sample=sample,
                prompt=item.prompt,
                latency_s=round(gen.latency_s, 3),
                params=sample_params.to_dict(),
            )
        except BackendError as e:
            last_error = str(e)
            if attempt < retries:
                sleep(backoff * 2**attempt)
    return Response(
        item_id=item.id,
        response="",
        model=backend.name,
        run_id=run_id,
        sample=sample,
        prompt=item.prompt,
        latency_s=round(time.perf_counter() - started, 3),
        error=last_error,
        params=sample_params.to_dict(),
    )


def run_evaluation(
    items: Sequence[Item],
    backend: Backend,
    out_path: str | Path,
    params: GenerationParams | None = None,
    samples: int = 1,
    retries: int = 2,
    backoff: float = 1.0,
    resume: bool = True,
    max_consecutive_errors: int = 5,
    run_id: str | None = None,
    progress: ProgressFn | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> RunSummary:
    """Run `backend` over `items`, appending one response per (item, sample) to `out_path`.

    Each response is written immediately, so an interrupted run loses nothing. With resume=True,
    units that already have a successful response from this model are skipped; failed ones are retried.
    """
    if samples < 1:
        raise ValueError("samples must be at least 1")
    params = params or GenerationParams()
    out_path = Path(out_path)
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    done: set[tuple[str, int]] = set()
    if out_path.exists():
        if resume:
            done = {(r.item_id, r.sample) for r in load_responses(out_path) if r.model == backend.name and r.ok}
        else:
            out_path.unlink()

    units = [(item, s) for item in items for s in range(samples)]
    pending = [(item, s) for item, s in units if (item.id, s) not in done]
    skipped = len(units) - len(pending)

    started = time.perf_counter()
    errors = consecutive = 0
    for n, (item, s) in enumerate(pending, 1):
        response = _generate_one(item, s, backend, params, run_id, retries, backoff, sleep)
        append_jsonl(out_path, response.to_dict())
        if response.ok:
            consecutive = 0
        else:
            errors += 1
            consecutive += 1
        if progress:
            progress(skipped + n, len(units), response)
        if consecutive >= max_consecutive_errors:
            raise BackendError(
                f"aborting after {consecutive} consecutive failures (last: {response.error}); "
                "progress is saved, so fix the problem and rerun to resume"
            )

    return RunSummary(
        run_id=run_id,
        model=backend.name,
        total=len(units),
        generated=len(pending),
        skipped=skipped,
        errors=errors,
        elapsed_s=time.perf_counter() - started,
        out_path=out_path,
    )
