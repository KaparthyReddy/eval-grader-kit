from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from typing import Callable, Sequence

from ..schema import Item, Response
from ..stats import cohens_kappa, wilson_interval
from .base import Grader, GraderError, GradingContext, build_grader
from .judge import JudgeGrader

MIN_RELIABLE_N = 30
ProgressFn = Callable[[int, int], None]


def interpret_kappa(kappa: float) -> str:
    """Landis & Koch (1977) verbal bands."""
    if kappa < 0:
        return "poor"
    if kappa <= 0.20:
        return "slight"
    if kappa <= 0.40:
        return "fair"
    if kappa <= 0.60:
        return "moderate"
    if kappa <= 0.80:
        return "substantial"
    return "almost perfect"


@dataclass(frozen=True)
class Disagreement:
    item_id: str
    model: str
    gold_pass: bool
    judge_pass: bool
    response: str
    reason: str


@dataclass(frozen=True)
class AgreementReport:
    judge: str
    n: int
    tp: int  # gold pass, judge pass
    fp: int  # gold fail, judge pass (false accept)
    fn: int  # gold pass, judge fail (false reject)
    tn: int
    accuracy: float
    accuracy_ci: tuple[float, float]
    kappa: float
    false_accept_rate: float | None
    false_reject_rate: float | None
    interpretation: str
    skipped: int
    notes: tuple[str, ...]
    disagreements: tuple[Disagreement, ...]

    def to_dict(self) -> dict:
        return asdict(self)


def synthetic_rubric(item: Item) -> list[dict]:
    """A single-criterion rubric the judge can apply to any checkable item."""
    if item.reference is not None:
        criterion = f"The response states or clearly arrives at the correct answer: {item.reference}"
    else:
        criterion = (
            "The response correctly and completely follows every instruction in the question, "
            "including any limits on format, length and wording."
        )
    return [{"criterion": criterion, "points": 1}]


def _swapped_negatives(responses: Sequence[Response]) -> list[Response]:
    """Pair each item with another item's response: almost always a wrong answer.

    Gold labels for these are still computed by the programmatic graders, never assumed.
    """
    pool = [r for r in responses if r.ok]
    swapped = []
    for i, r in enumerate(pool):
        for step in range(1, len(pool)):
            other = pool[(i + step) % len(pool)]
            if other.item_id != r.item_id:
                swapped.append(replace(r, response=other.response, model=f"{r.model} (swapped)"))
                break
    return swapped


def _gold(item: Item, response: str, ctx: GradingContext, cache: dict) -> bool | None:
    """Programmatic verdict for a response, or None when the item has no usable programmatic grader."""
    if item.id not in cache:
        specs = [s for s in item.grading if s.get("type") != "judge"]
        try:
            cache[item.id] = [build_grader(s, ctx) for s in specs]
        except GraderError:
            cache[item.id] = []
    graders: list[Grader] = cache[item.id]
    if not graders:
        return None
    results = [g.run(item, response) for g in graders]
    weighted = [r for r in results if r.weight > 0]
    if not weighted or any(r.error for r in weighted):
        return None
    return all(r.passed for r in weighted)


def compute_agreement(
    items: Sequence[Item],
    responses: Sequence[Response],
    ctx: GradingContext,
    negatives: bool = False,
    max_disagreements: int = 20,
    progress: ProgressFn | None = None,
) -> AgreementReport:
    """Compare an LLM judge against programmatic gold labels on the same responses."""
    if ctx.judge is None:
        raise GraderError("agreement needs a judge backend")
    by_id = {item.id: item for item in items}
    real = list(responses)
    pool = real + (_swapped_negatives(real) if negatives else [])

    tp = fp = fn = tn = skipped = judge_errors = 0
    disagreements: list[Disagreement] = []
    gold_cache: dict = {}

    for n, r in enumerate(pool, 1):
        item = by_id.get(r.item_id)
        gold = _gold(item, r.response, ctx, gold_cache) if item is not None and r.ok else None
        if gold is None:
            skipped += 1
        else:
            judge = JudgeGrader(
                {"type": "judge", "rubric": synthetic_rubric(item), "pass_threshold": 1.0, "use_reference": False},
                ctx,
            )
            result = judge.run(item, r.response)
            if result.error:
                judge_errors += 1
                skipped += 1
            else:
                verdict = result.passed
                if gold and verdict:
                    tp += 1
                elif gold:
                    fn += 1
                elif verdict:
                    fp += 1
                else:
                    tn += 1
                if gold != verdict and len(disagreements) < max_disagreements:
                    verdicts = result.meta.get("verdicts") or [{}]
                    disagreements.append(
                        Disagreement(item.id, r.model, gold, verdict, r.response[:200], str(verdicts[0].get("reason", "")))
                    )
        if progress:
            progress(n, len(pool))

    total = tp + fp + fn + tn
    kappa = cohens_kappa(tp, fp, fn, tn)

    notes = []
    if total == 0:
        notes.append("no comparable (gold, judge) pairs were found; check that the dataset has programmatic graders")
    elif total < MIN_RELIABLE_N:
        notes.append(f"small sample (n={total}); treat these numbers as indicative only")
    if total and tp + fn == total:
        notes.append("every gold label is 'pass', so this cannot measure the judge's ability to reject; try --negatives")
    if total and fp + tn == total:
        notes.append("every gold label is 'fail', so this cannot measure the judge's ability to accept")
    if judge_errors:
        notes.append(f"{judge_errors} judge call(s) failed and were skipped")
    if any(r.model == ctx.judge.name for r in real):
        notes.append("the judge model also produced some graded responses (possible self-preference bias)")

    return AgreementReport(
        judge=ctx.judge.name,
        n=total,
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        accuracy=(tp + tn) / total if total else 0.0,
        accuracy_ci=wilson_interval(tp + tn, total),
        kappa=kappa,
        false_accept_rate=fp / (fp + tn) if fp + tn else None,
        false_reject_rate=fn / (fn + tp) if fn + tp else None,
        interpretation=interpret_kappa(kappa),
        skipped=skipped,
        notes=tuple(notes),
        disagreements=tuple(disagreements),
    )
