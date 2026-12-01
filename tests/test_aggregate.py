import pytest
from helpers import make_grade, write_lines

from evalkit.grading import compare_models, load_grades, pairwise_comparisons, summarize


def sample_grades():
    grades = [make_grade("A", f"i{i}", passed=i < 3, tags=("t1",) if i < 2 else ("t2",)) for i in range(4)]
    grades += [make_grade("B", f"i{i}", passed=i < 2, tags=("t1",) if i < 2 else ("t2",)) for i in range(4)]
    grades.append(make_grade("A", "x", status="grader_error"))
    grades.append(make_grade("B", "y", status="response_error"))
    return grades


def test_summaries_are_sorted_best_first():
    a, b = summarize(sample_grades())
    assert (a.model, b.model) == ("A", "B")


def test_summary_details_for_a_model_with_ungraded_records():
    a = summarize(sample_grades())[0]
    assert (a.n_records, a.n_scored, a.n_passed, a.n_ungraded) == (5, 4, 3, 1)
    assert a.pass_rate == 0.75 and a.mean_score == pytest.approx(0.75)
    assert a.by_tag == {"t1": (2, 2), "t2": (1, 2)}
    assert a.by_dataset == {"d": (3, 4)}
    assert a.by_grader == {"contains": (3, 4)}
    assert a.pass_ci[0] < a.pass_rate < a.pass_ci[1]


def test_response_errors_count_against_the_model():
    b = summarize(sample_grades())[1]
    assert (b.n_scored, b.n_response_errors, b.n_ungraded) == (5, 1, 0)
    assert b.pass_rate == pytest.approx(0.4)
    assert b.by_tag == {"t1": (2, 2), "t2": (0, 2)}


def test_empty_input():
    assert summarize([]) == []


def test_compare_models_on_shared_items():
    c = compare_models(sample_grades(), "A", "B")
    assert c.n_items == 4
    assert (c.a_wins, c.b_wins, c.ties) == (1, 0, 3)
    assert c.mean_score_diff == pytest.approx(0.25)
    assert c.winner is None
    assert c.sign_p == 1.0


def test_compare_models_clear_winner():
    grades = [make_grade("A", f"i{i}", passed=True) for i in range(8)]
    grades += [make_grade("B", f"i{i}", passed=False) for i in range(8)]
    c = compare_models(grades, "A", "B")
    assert c.winner == "A" and c.a_wins == 8
    assert c.sign_p == pytest.approx(2 / 256)
    assert compare_models(grades, "B", "A").winner == "A"


def test_repeated_samples_are_averaged_per_item():
    grades = [
        make_grade("A", "i0", passed=True, sample=0),
        make_grade("A", "i0", passed=False, sample=1),
        make_grade("B", "i0", passed=True),
    ]
    c = compare_models(grades, "A", "B")
    assert (c.a_wins, c.b_wins) == (0, 1)


def test_items_are_keyed_by_dataset_too():
    grades = [
        make_grade("A", "i0", passed=True, dataset="d1"),
        make_grade("A", "i0", passed=False, dataset="d2"),
        make_grade("B", "i0", passed=True, dataset="d1"),
        make_grade("B", "i0", passed=True, dataset="d2"),
    ]
    c = compare_models(grades, "A", "B")
    assert c.n_items == 2 and c.b_wins == 1


def test_pairwise_comparisons():
    grades = [make_grade(m, "i0") for m in ("A", "B", "C")]
    assert len(pairwise_comparisons(grades)) == 3


def test_load_grades_from_files_and_directories(tmp_path):
    records = [make_grade("A", "i0").to_dict(), make_grade("B", "i1", passed=False).to_dict()]
    write_lines(tmp_path / "grades" / "one.jsonl", records[:1])
    write_lines(tmp_path / "grades" / "two.jsonl", records[1:])
    assert [g.item_id for g in load_grades(tmp_path / "grades")] == ["i0", "i1"]
    assert len(load_grades(tmp_path / "grades" / "one.jsonl")) == 1


def test_load_grades_reports_the_bad_line(tmp_path):
    write_lines(tmp_path / "grades.jsonl", [{"item_id": "x"}])
    with pytest.raises(ValueError, match=r"grades\.jsonl:1"):
        load_grades(tmp_path / "grades.jsonl")
