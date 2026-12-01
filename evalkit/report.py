from __future__ import annotations

from collections import Counter
from typing import Sequence

from .grading.aggregate import ModelComparison, ModelSummary, pairwise_comparisons, summarize
from .grading.base import ItemGrade


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _ci(low: float, high: float) -> str:
    return f"{low:.0%}-{high:.0%}"


def model_table(summaries: Sequence[ModelSummary]) -> str:
    rows = []
    for i, s in enumerate(summaries, 1):
        rows.append(
            [
                i,
                f"`{s.model}`",
                s.n_scored,
                f"{s.pass_rate:.0%} ({_ci(*s.pass_ci)})",
                f"{s.mean_score:.3f} [{s.score_ci[0]:.3f}, {s.score_ci[1]:.3f}]",
                s.n_response_errors,
                s.n_ungraded,
            ]
        )
    headers = ["#", "Model", "Scored", "Pass rate (95% CI)", "Mean score (95% CI)", "Response errors", "Ungraded"]
    return md_table(headers, rows)


def breakdown_table(summaries: Sequence[ModelSummary], attr: str, label: str) -> str:
    keys = sorted({k for s in summaries for k in getattr(s, attr)})
    if not keys:
        return "_No data._"
    rows = []
    for s in summaries:
        data = getattr(s, attr)
        rows.append([f"`{s.model}`", *[f"{data[k][0]}/{data[k][1]}" if k in data else "-" for k in keys]])
    return md_table([label, *keys], rows)


def comparison_table(comparisons: Sequence[ModelComparison]) -> str:
    rows = []
    for c in comparisons:
        low, high = c.score_diff_ci
        verdict = f"`{c.winner}` better" if c.winner else "no clear difference"
        rows.append(
            [
                f"`{c.model_a}`",
                f"`{c.model_b}`",
                c.n_items,
                f"{c.a_wins}/{c.b_wins}/{c.ties}",
                f"{c.mean_score_diff:+.3f} [{low:+.3f}, {high:+.3f}]",
                f"{c.sign_p:.2f}",
                verdict,
            ]
        )
    headers = ["A", "B", "Shared items", "A wins/B wins/ties", "Score diff A-B (95% CI)", "Sign-test p", "Verdict"]
    return md_table(headers, rows)


def failure_examples(grades: Sequence[ItemGrade], per_model: int = 5) -> str:
    blocks = []
    for model in sorted({g.model for g in grades}):
        fails = [g for g in grades if g.model == model and g.scored and g.passed is False][:per_model]
        if not fails:
            continue
        lines = [f"**`{model}`**", ""]
        for g in fails:
            reason = next((r.detail for r in g.results if not r.passed and r.detail), g.response_error or "failed")
            resp = " ".join(g.response.split())[:80]
            lines.append(f"- `{g.dataset or '-'}:{g.item_id}`: {reason} (response: {resp!r})")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def problems_section(grades: Sequence[ItemGrade]) -> str:
    counts: Counter = Counter()
    for g in grades:
        if g.scored:
            continue
        message = next((r.error for r in g.results if r.error), g.status)
        counts[(g.status, message)] += 1
    return "\n".join(f"- {n} x `{status}`: {message}" for (status, message), n in counts.most_common(10))


def _rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0%}"


def agreement_section(ag: dict) -> str:
    low, high = ag["accuracy_ci"]
    rows = [
        ["Judge", f"`{ag['judge']}`"],
        ["Pairs compared", ag["n"]],
        ["Accuracy vs gold (95% CI)", f"{ag['accuracy']:.0%} ({low:.0%}-{high:.0%})"],
        ["Cohen's kappa", f"{ag['kappa']:.2f} ({ag['interpretation']})"],
        ["False-accept rate (judge passes a gold fail)", _rate(ag.get("false_accept_rate"))],
        ["False-reject rate (judge fails a gold pass)", _rate(ag.get("false_reject_rate"))],
        ["Skipped", ag["skipped"]],
    ]
    parts = [md_table(["Metric", "Value"], rows)]
    if ag.get("notes"):
        parts.append("\n".join(f"- {n}" for n in ag["notes"]))
    disagreements = ag.get("disagreements") or []
    if disagreements:
        lines = ["**Disagreements**", ""]
        for d in disagreements[:10]:
            gold = "pass" if d["gold_pass"] else "fail"
            judge = "pass" if d["judge_pass"] else "fail"
            lines.append(f"- `{d['item_id']}` ({d['model']}): gold {gold}, judge {judge}. {d.get('reason', '')}".rstrip())
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def build_report(grades: Sequence[ItemGrade], agreement: dict | None = None, seed: int = 0) -> str:
    summaries = summarize(grades, seed=seed)
    comparisons = pairwise_comparisons(grades, seed=seed)

    sections = [
        "# evalkit report",
        f"{len(grades)} graded records, {len(summaries)} models.",
        "## Leaderboard",
        model_table(summaries),
        "## By dataset",
        breakdown_table(summaries, "by_dataset", "Model"),
        "## By tag",
        breakdown_table(summaries, "by_tag", "Model"),
        "## By grader",
        breakdown_table(summaries, "by_grader", "Model"),
    ]
    if len(summaries) > 1:
        sections += [
            "## Head-to-head",
            comparison_table(comparisons),
            "Wins compare per-item pass rates. The score difference is a paired bootstrap over shared items, "
            "and a verdict is given only when its 95% interval excludes zero.",
        ]
    examples = failure_examples(grades)
    if examples:
        sections += ["## Example failures", examples]
    problems = problems_section(grades)
    if problems:
        sections += ["## Grading problems", "Excluded from the rates above:", problems]
    if agreement:
        sections += ["## Judge validation", agreement_section(agreement)]
    sections += [
        "## Method notes",
        "- An item passes when every weighted grader passes; its score is the weighted mean of grader scores.\n"
        "- A response error (the model produced nothing) counts as a failure. Grader errors, unknown items and "
        "items without graders are excluded from rates and listed under Grading problems.\n"
        "- Pass rates use Wilson intervals; mean scores use a bootstrap over records.\n"
        "- LLM-judge results are only as trustworthy as the judge validation shows.",
    ]
    return "\n\n".join(sections) + "\n"
