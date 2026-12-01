import json

from helpers import judge_ctx, make_item, make_response, verdicts

from evalkit.grading import (
    GraderResult,
    GradingContext,
    ItemGrade,
    combine_results,
    grade_response,
    grade_responses,
)

QA = make_item("q1", "Capital of France?", "Paris", grading=[{"type": "contains", "answers": ["Paris"]}], tags=["qa"])


def test_pass_and_fail():
    ok, bad = grade_responses([QA], [make_response("q1", "Paris"), make_response("q1", "Rome", sample=1)])
    assert (ok.status, ok.passed, ok.score) == ("graded", True, 1.0)
    assert (bad.status, bad.passed, bad.score) == ("graded", False, 0.0)


def test_metadata_is_propagated_and_responses_are_clipped():
    r = make_response("q1", "Paris" + "x" * 5000, model="mm", sample=3)
    g = grade_responses([QA], [r], dataset="ds")[0]
    assert (g.model, g.sample, g.dataset, g.tags) == ("mm", 3, "ds", ("qa",))
    assert len(g.response) == 2000


def test_weighted_score_and_strict_pass():
    item = make_item(
        "w",
        grading=[
            {"type": "contains", "answers": ["a"], "weight": 3},
            {"type": "constraints", "max_words": 1},
        ],
    )
    g = grade_response(item, make_response("w", "a b"))
    assert g.score == 0.75 and g.passed is False


def test_zero_weight_graders_are_informational():
    item = make_item(
        "w",
        grading=[
            {"type": "contains", "answers": ["a"]},
            {"type": "constraints", "max_words": 1, "weight": 0},
        ],
    )
    g = grade_response(item, make_response("w", "a b"))
    assert g.score == 1.0 and g.passed is True
    assert len(g.results) == 2 and g.results[1].passed is False


def test_unknown_item_is_reported_not_scored():
    g = grade_responses([QA], [make_response("nope", "x")])[0]
    assert g.status == "unknown_item" and g.score is None and not g.scored


def test_response_errors_count_as_failures():
    g = grade_responses([QA], [make_response("q1", "", error="timeout")])[0]
    assert (g.status, g.score, g.passed, g.response_error) == ("response_error", 0.0, False, "timeout")
    assert g.scored


def test_items_without_graders_are_ungraded():
    g = grade_responses([make_item("n")], [make_response("n", "x")])[0]
    assert g.status == "no_grader" and g.score is None


def test_invalid_grader_spec_becomes_a_grader_error():
    item = make_item("b", grading=[{"type": "nope"}])
    g = grade_responses([item], [make_response("b", "x")])[0]
    assert g.status == "grader_error"
    assert g.results[0].grader == "spec" and "unknown grader type" in g.results[0].error


def test_a_failing_grader_makes_the_item_ungraded():
    item = make_item("j", grading=[{"type": "judge", "rubric": [{"criterion": "x", "points": 1}]}])
    g = grade_responses([item], [make_response("j", "x")])[0]
    assert g.status == "grader_error" and g.score is None and "LLM judge" in g.results[0].error


def test_judge_items_use_the_context_backend():
    item = make_item("j", grading=[{"type": "judge", "rubric": [{"criterion": "x", "points": 1}]}])
    ctx, backend = judge_ctx(verdicts(True))
    g = grade_responses([item], [make_response("j", "x")], ctx)[0]
    assert g.status == "graded" and g.passed is True
    assert len(backend.prompts) == 1


def test_progress_callback():
    calls = []
    grade_responses([QA], [make_response("q1", "Paris"), make_response("q1", "Rome")], progress=lambda n, t, g: calls.append((n, t)))
    assert calls == [(1, 2), (2, 2)]


def test_combine_results_edge_cases():
    assert combine_results([])[0] == "no_grader"
    assert combine_results([GraderResult("x", 0.0, False, 1.0, "", "boom")])[0] == "grader_error"
    assert combine_results([GraderResult("x", 1.0, True, 0.0)])[0] == "no_grader"


def test_grade_records_round_trip_through_json():
    g = grade_responses([QA], [make_response("q1", "Paris")], dataset="ds")[0]
    assert ItemGrade.from_dict(json.loads(json.dumps(g.to_dict()))) == g
