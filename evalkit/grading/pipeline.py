from __future__ import annotations

from typing import Callable, Sequence

from ..schema import Item, Response
from .base import (
    GRADED,
    GRADER_ERROR,
    NO_GRADER,
    RESPONSE_ERROR,
    UNKNOWN_ITEM,
    Grader,
    GraderError,
    GraderResult,
    GradingContext,
    ItemGrade,
    build_grader,
)

RESPONSE_CLIP = 2000
ProgressFn = Callable[[int, int, ItemGrade], None]


def build_graders(item: Item, ctx: GradingContext | None = None) -> list[Grader]:
    return [build_grader(spec, ctx) for spec in item.grading]


def combine_results(results: Sequence[GraderResult]) -> tuple[str, float | None, bool | None]:
    """Combine grader results into (status, score, passed).

    Zero-weight graders are informational only. Any error in a weighted grader makes the whole item
    ungradable rather than silently scoring it on partial evidence.
    """
    weighted = [r for r in results if r.weight > 0]
    if not weighted:
        return NO_GRADER, None, None
    if any(r.error for r in weighted):
        return GRADER_ERROR, None, None
    total = sum(r.weight for r in weighted)
    score = sum(r.score * r.weight for r in weighted) / total
    return GRADED, score, all(r.passed for r in weighted)


def grade_response(
    item: Item,
    response: Response,
    ctx: GradingContext | None = None,
    graders: "Sequence[Grader] | GraderError | None" = None,
    dataset: str = "",
) -> ItemGrade:
    ctx = ctx or GradingContext()
    common = dict(
        item_id=item.id,
        model=response.model,
        sample=response.sample,
        run_id=response.run_id,
        dataset=dataset,
        tags=item.tags,
        response=response.response[:RESPONSE_CLIP],
        response_error=response.error,
    )
    if not response.ok:
        return ItemGrade(status=RESPONSE_ERROR, score=0.0, passed=False, **common)

    if graders is None:
        try:
            graders = build_graders(item, ctx)
        except GraderError as e:
            graders = e
    if isinstance(graders, GraderError):
        failure = GraderResult("spec", 0.0, False, 1.0, "", str(graders))
        return ItemGrade(status=GRADER_ERROR, score=None, passed=None, results=(failure,), **common)

    results = tuple(g.run(item, response.response) for g in graders)
    status, score, passed = combine_results(results)
    return ItemGrade(status=status, score=score, passed=passed, results=results, **common)


def grade_responses(
    items: Sequence[Item],
    responses: Sequence[Response],
    ctx: GradingContext | None = None,
    dataset: str = "",
    progress: ProgressFn | None = None,
) -> list[ItemGrade]:
    """Grade every response against its dataset item."""
    ctx = ctx or GradingContext()
    by_id = {item.id: item for item in items}
    cache: dict[str, "list[Grader] | GraderError"] = {}
    grades: list[ItemGrade] = []

    for n, response in enumerate(responses, 1):
        item = by_id.get(response.item_id)
        if item is None:
            grade = ItemGrade(
                item_id=response.item_id,
                model=response.model,
                status=UNKNOWN_ITEM,
                score=None,
                passed=None,
                sample=response.sample,
                run_id=response.run_id,
                dataset=dataset,
                response=response.response[:RESPONSE_CLIP],
                response_error=response.error,
            )
        else:
            if item.id not in cache:
                try:
                    cache[item.id] = build_graders(item, ctx)
                except GraderError as e:
                    cache[item.id] = e
            grade = grade_response(item, response, ctx, cache[item.id], dataset)
        grades.append(grade)
        if progress:
            progress(n, len(responses), grade)
    return grades
