from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from ..io import iter_jsonl
from ..paths import expand_jsonl_paths
from ..stats import bootstrap_ci, mean, paired_bootstrap_diff, sign_test_p, wilson_interval
from .base import GRADED, ItemGrade


def load_grades(paths) -> list[ItemGrade]:
    """Load grade records from files or directories of grade JSONL."""
    grades: list[ItemGrade] = []
    for file in expand_jsonl_paths(paths):
        for lineno, record in iter_jsonl(file):
            try:
                grades.append(ItemGrade.from_dict(record))
            except ValueError as e:
                raise ValueError(f"{file}:{lineno}: {e}") from e
    return grades


@dataclass(frozen=True)
class ModelSummary:
    model: str
    n_records: int
    n_scored: int            # graded + response errors
    n_passed: int
    n_ungraded: int          # grader errors, unknown items, items without graders
    n_response_errors: int
    pass_rate: float
    pass_ci: tuple[float, float]
    mean_score: float
    score_ci: tuple[float, float]
    by_tag: dict[str, tuple[int, int]]      # tag -> (passed, total)
    by_dataset: dict[str, tuple[int, int]]
    by_grader: dict[str, tuple[int, int]]   # grader type -> (passed, total) over individual grader results


def _tally(table: dict[str, list[int]], key: str, ok: bool) -> None:
    cell = table.setdefault(key, [0, 0])
    cell[0] += int(bool(ok))
    cell[1] += 1


def _freeze(table: dict[str, list[int]]) -> dict[str, tuple[int, int]]:
    return {k: (v[0], v[1]) for k, v in sorted(table.items())}


def summarize(grades: Iterable[ItemGrade], seed: int = 0) -> list[ModelSummary]:
    """One summary per model, best first."""
    by_model: dict[str, list[ItemGrade]] = defaultdict(list)
    for g in grades:
        by_model[g.model].append(g)

    summaries = []
    for model, records in by_model.items():
        scored = [g for g in records if g.scored]
        passed = sum(1 for g in scored if g.passed)
        scores = [g.score for g in scored]

        tags: dict[str, list[int]] = {}
        datasets: dict[str, list[int]] = {}
        graders: dict[str, list[int]] = {}
        for g in scored:
            for tag in g.tags:
                _tally(tags, tag, g.passed)
            _tally(datasets, g.dataset or "(unnamed)", g.passed)
            if g.status == GRADED:
                for r in g.results:
                    if r.error is None:
                        _tally(graders, r.grader, r.passed)

        summaries.append(
            ModelSummary(
                model=model,
                n_records=len(records),
                n_scored=len(scored),
                n_passed=passed,
                n_ungraded=len(records) - len(scored),
                n_response_errors=sum(1 for g in scored if g.response_error),
                pass_rate=passed / len(scored) if scored else 0.0,
                pass_ci=wilson_interval(passed, len(scored)),
                mean_score=mean(scores),
                score_ci=bootstrap_ci(scores, seed=seed),
                by_tag=_freeze(tags),
                by_dataset=_freeze(datasets),
                by_grader=_freeze(graders),
            )
        )
    summaries.sort(key=lambda s: (-s.pass_rate, -s.mean_score, s.model))
    return summaries


@dataclass(frozen=True)
class ModelComparison:
    model_a: str
    model_b: str
    n_items: int
    a_wins: int  # items where A's pass rate beat B's
    b_wins: int
    ties: int
    mean_score_diff: float  # A minus B over shared items
    score_diff_ci: tuple[float, float]
    sign_p: float
    winner: str | None  # set only when the score-difference CI excludes zero


def _per_item(grades: Sequence[ItemGrade], model: str) -> dict[tuple[str, str], tuple[float, float]]:
    """(dataset, item) -> (mean pass, mean score) for one model, averaging repeated samples."""
    acc: dict[tuple[str, str], list[ItemGrade]] = defaultdict(list)
    for g in grades:
        if g.model == model and g.scored:
            acc[(g.dataset, g.item_id)].append(g)
    return {
        key: (mean([1.0 if g.passed else 0.0 for g in recs]), mean([g.score for g in recs]))
        for key, recs in acc.items()
    }


def compare_models(grades: Iterable[ItemGrade], a: str, b: str, seed: int = 0) -> ModelComparison:
    grades = list(grades)
    pa, pb = _per_item(grades, a), _per_item(grades, b)
    shared = sorted(set(pa) & set(pb))

    a_wins = sum(1 for k in shared if pa[k][0] > pb[k][0])
    b_wins = sum(1 for k in shared if pa[k][0] < pb[k][0])
    diff, low, high = paired_bootstrap_diff([pa[k][1] for k in shared], [pb[k][1] for k in shared], seed=seed)
    return ModelComparison(
        model_a=a,
        model_b=b,
        n_items=len(shared),
        a_wins=a_wins,
        b_wins=b_wins,
        ties=len(shared) - a_wins - b_wins,
        mean_score_diff=diff,
        score_diff_ci=(low, high),
        sign_p=sign_test_p(a_wins, b_wins),
        winner=a if low > 0 else b if high < 0 else None,
    )


def pairwise_comparisons(grades: Iterable[ItemGrade], seed: int = 0) -> list[ModelComparison]:
    grades = list(grades)
    order = [s.model for s in summarize(grades, seed=seed)]
    return [
        compare_models(grades, order[i], order[j], seed=seed)
        for i in range(len(order))
        for j in range(i + 1, len(order))
    ]
