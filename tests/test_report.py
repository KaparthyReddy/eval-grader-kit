from helpers import judge_ctx, make_grade, make_item, make_response, verdicts

from evalkit.grading import compute_agreement, summarize
from evalkit.report import (
    agreement_section,
    breakdown_table,
    build_report,
    comparison_table,
    md_table,
    model_table,
)
from evalkit.grading.aggregate import compare_models


def grades():
    out = [make_grade("A", f"i{i}", passed=True, tags=("qa",)) for i in range(4)]
    out += [make_grade("B", f"i{i}", passed=i < 2, tags=("qa",), detail="expected Paris") for i in range(4)]
    return out


def test_md_table():
    assert md_table(["a", "b"], [[1, 2]]) == "| a | b |\n|---|---|\n| 1 | 2 |"


def test_model_table():
    table = model_table(summarize(grades()))
    assert "`A`" in table and "100%" in table and "50%" in table


def test_breakdown_table():
    table = breakdown_table(summarize(grades()), "by_tag", "Model")
    assert "qa" in table and "4/4" in table and "2/4" in table
    assert breakdown_table(summarize([make_grade("A", "i", status="grader_error")]), "by_tag", "Model") == "_No data._"


def test_comparison_table_verdicts():
    many = [make_grade("A", f"i{i}", passed=True) for i in range(8)] + [make_grade("B", f"i{i}", passed=False) for i in range(8)]
    assert "`A` better" in comparison_table([compare_models(many, "A", "B")])
    assert "no clear difference" in comparison_table([compare_models(grades(), "A", "B")])


def test_build_report_has_every_section():
    report = build_report(grades() + [make_grade("A", "x", status="grader_error")])
    for heading in (
        "# evalkit report", "## Leaderboard", "## By dataset", "## By tag", "## By grader",
        "## Head-to-head", "## Example failures", "## Grading problems", "## Method notes",
    ):
        assert heading in report
    assert "expected Paris" in report
    assert "1 x `grader_error`" in report


def test_single_model_report_skips_head_to_head():
    assert "## Head-to-head" not in build_report([make_grade("A", "i0")])


def test_report_includes_judge_validation_when_given():
    ctx, _ = judge_ctx(verdicts(True), verdicts(False))
    item = make_item("a", "Capital?", "Paris", grading=[{"type": "contains", "answers": ["Paris"]}])
    agreement = compute_agreement([item], [make_response("a", "Paris"), make_response("a", "Rome", sample=1)], ctx).to_dict()
    report = build_report(grades(), agreement)
    assert "## Judge validation" in report and "Cohen's kappa" in report
    assert "almost perfect" in agreement_section(agreement)
