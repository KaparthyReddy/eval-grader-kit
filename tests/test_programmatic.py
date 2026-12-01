import json

import pytest
from helpers import make_item

from evalkit.grading import GraderError, build_grader
from evalkit.grading.textutil import FENCE


def run(spec, text, **item_kw):
    return build_grader(spec).run(make_item(**item_kw), text)


# exact_match
def test_exact_match_ignores_case_and_edge_punctuation():
    r = run({"type": "exact_match", "answers": ["Paris"]}, "  paris. ")
    assert r.passed and r.score == 1.0 and r.error is None


def test_exact_match_rejects_extra_words():
    assert not run({"type": "exact_match", "answers": ["Paris"]}, "It is Paris").passed


def test_exact_match_accepts_alternatives():
    assert run({"type": "exact_match", "answers": ["buenos d\u00edas", "buenos dias"]}, "Buenos dias").passed


def test_exact_match_uses_the_reference_by_default():
    assert run({"type": "exact_match"}, "Au.", reference="Au").passed


def test_exact_match_case_sensitive():
    assert not run({"type": "exact_match", "answers": ["Paris"], "case_sensitive": True}, "paris").passed


def test_exact_match_without_answers_or_reference_is_a_grader_error():
    r = run({"type": "exact_match"}, "x")
    assert r.error and "needs" in r.error and not r.passed


# contains
def test_contains_uses_word_boundaries():
    spec = {"type": "contains", "answers": ["0", "zero"]}
    assert run(spec, "0\u00b0C").passed
    assert run(spec, "It is zero.").passed
    assert not run(spec, "10 degrees").passed


def test_contains_mode_all():
    spec = {"type": "contains", "answers": ["a", "b"], "mode": "all"}
    assert run(spec, "a and b").passed
    assert not run(spec, "a only").passed


def test_contains_forbidden_terms():
    spec = {"type": "contains", "answers": ["a"], "must_not_contain": ["b"]}
    assert not run(spec, "a b").passed
    assert run(spec, "a c").passed


def test_contains_is_case_insensitive_unless_asked():
    assert run({"type": "contains", "answers": ["Paris"]}, "paris").passed
    assert not run({"type": "contains", "answers": ["Paris"], "case_sensitive": True}, "paris").passed


# regex
def test_regex_search_and_fullmatch():
    assert run({"type": "regex", "pattern": r"^\d+$"}, "123").passed
    assert not run({"type": "regex", "pattern": r"^\d+$"}, "12a").passed
    assert run({"type": "regex", "pattern": "ab"}, "abc").passed
    assert not run({"type": "regex", "pattern": "ab", "mode": "fullmatch"}, "abc").passed


def test_regex_flags():
    assert run({"type": "regex", "pattern": "paris", "flags": "i"}, "PARIS").passed
    assert not run({"type": "regex", "pattern": "paris"}, "PARIS").passed


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "regex", "pattern": "("},
        {"type": "regex"},
        {"type": "regex", "pattern": "a", "flags": "x"},
        {"type": "regex", "pattern": "a", "mode": "nope"},
    ],
)
def test_regex_rejects_bad_specs(spec):
    with pytest.raises(GraderError):
        build_grader(spec)


# numeric
def test_numeric_uses_the_last_number_by_default():
    spec = {"type": "numeric", "answer": 150}
    assert run(spec, "60 x 2.5 = 150 km. The answer is 150.").passed
    assert not run({"type": "numeric", "answer": 36}, "The answer is 36 (not 40)").passed


def test_numeric_positions():
    text = "The answer is 36 (not 40)"
    assert run({"type": "numeric", "answer": 36, "position": "first"}, text).passed
    assert run({"type": "numeric", "answer": 36, "position": "any"}, text).passed


def test_numeric_tolerances():
    assert run({"type": "numeric", "answer": 3.14, "tolerance": 0.01}, "3.141").passed
    assert not run({"type": "numeric", "answer": 3.14, "tolerance": 0.01}, "3.2").passed
    assert run({"type": "numeric", "answer": 100, "rel_tolerance": 0.05}, "104").passed
    assert not run({"type": "numeric", "answer": 100, "rel_tolerance": 0.05}, "106").passed


def test_numeric_handles_formatting():
    assert run({"type": "numeric", "answer": 1024}, "That is 1,024.").passed
    assert run({"type": "numeric", "answer": 30}, "The sale price is $30").passed


def test_numeric_without_a_number_fails():
    r = run({"type": "numeric", "answer": 4}, "four")
    assert not r.passed and "no number" in r.detail


def test_numeric_takes_the_answer_from_the_reference():
    assert run({"type": "numeric"}, "so 21", reference="21").passed
    r = run({"type": "numeric"}, "so 21", reference="abc")
    assert r.error and "reference" in r.error


def test_numeric_rejects_bad_position():
    with pytest.raises(GraderError):
        build_grader({"type": "numeric", "answer": 1, "position": "middle"})


# json_fields
SPEC = {"type": "json_fields", "required": {"name": "Ana", "age": 30}}


def test_json_fields_accepts_extra_keys_and_surrounding_text():
    assert run(SPEC, 'Sure: {"name": "Ana", "age": 30, "x": 1}').passed


def test_json_fields_accepts_fenced_json():
    text = f"{FENCE}json\n{json.dumps({'name': 'Ana', 'age': 30})}\n{FENCE}"
    assert run(SPEC, text).passed


def test_json_fields_strict_mode():
    strict = {**SPEC, "strict": True}
    assert not run(strict, 'Sure: {"name": "Ana", "age": 30}').passed
    assert run(strict, '{"name": "Ana", "age": 30}').passed


def test_json_fields_is_type_aware():
    assert not run(SPEC, '{"name": "Ana", "age": "30"}').passed
    ok = {"type": "json_fields", "required": {"ok": True}}
    assert not run(ok, '{"ok": 1}').passed
    assert run(ok, '{"ok": true}').passed


def test_json_fields_forbid_extra_and_required_keys():
    spec = {"type": "json_fields", "required": {"a": 1}, "forbid_extra": True}
    assert not run(spec, '{"a": 1, "b": 2}').passed
    assert run(spec, '{"a": 1}').passed
    keys = {"type": "json_fields", "required_keys": ["a", "b"]}
    assert run(keys, '{"a": 1, "b": null}').passed
    assert not run(keys, '{"a": 1}').passed


def test_json_fields_ignore_case_and_missing_json():
    assert run({"type": "json_fields", "required": {"city": "paris"}, "ignore_case": True}, '{"city": "Paris"}').passed
    r = run(SPEC, "no json here")
    assert not r.passed and "no JSON object" in r.detail


def test_json_fields_needs_something_to_check():
    with pytest.raises(GraderError):
        build_grader({"type": "json_fields"})


# constraints
def test_constraints_word_bounds():
    spec = {"type": "constraints", "min_words": 3, "max_words": 5}
    assert run(spec, "one two three").passed
    assert not run(spec, "one two").passed
    assert not run(spec, "one two three four five six").passed


def test_constraints_include_exclude_and_case():
    spec = {"type": "constraints", "must_include": ["bright"], "must_not_include": ["hot"]}
    assert run(spec, "The sun is bright.").passed
    assert not run(spec, "The sun is bright and hot.").passed
    assert run(spec, "A photo of a bright star.").passed
    assert run({"type": "constraints", "all_lowercase": True}, "all lower").passed
    assert not run({"type": "constraints", "all_lowercase": True}, "Not lower").passed
    assert run({"type": "constraints", "all_uppercase": True}, "LOUD").passed


def test_constraints_sentences_and_lines():
    assert not run({"type": "constraints", "max_sentences": 2}, "One. Two. Three.").passed
    assert run({"type": "constraints", "min_lines": 2}, "- a\n- b").passed
    assert not run({"type": "constraints", "max_lines": 1}, "- a\n- b").passed


def test_constraints_report_which_checks_failed():
    r = run({"type": "constraints", "max_words": 1, "must_include": ["blue"]}, "The sky is blue")
    assert not r.passed
    assert r.meta["checks"] == {"max_words": False, "include:blue": True}


@pytest.mark.parametrize(
    "spec",
    [
        {"type": "constraints"},
        {"type": "constraints", "max_words": "ten"},
        {"type": "constraints", "max_words": -1},
        {"type": "constraints", "must_include": "blue"},
        {"type": "constraints", "max_words": 3, "bogus": 1},
    ],
)
def test_constraints_reject_bad_specs(spec):
    with pytest.raises(GraderError):
        build_grader(spec)


# common behaviour
def test_weight_is_carried_and_validated():
    assert run({"type": "contains", "answers": ["a"], "weight": 2.5}, "a").weight == 2.5
    with pytest.raises(GraderError):
        build_grader({"type": "contains", "answers": ["a"], "weight": -1})
    with pytest.raises(GraderError):
        build_grader({"type": "contains", "answers": ["a"], "weight": "heavy"})


def test_unknown_grader_type_lists_the_available_ones():
    with pytest.raises(GraderError, match="unknown grader type"):
        build_grader({"type": "nope"})
