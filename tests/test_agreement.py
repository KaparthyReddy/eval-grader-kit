import json

import pytest
from helpers import judge_ctx, make_item, make_response, verdicts

from evalkit.backends import BackendError
from evalkit.grading import compute_agreement, interpret_kappa
from evalkit.grading.agreement import _swapped_negatives

ITEMS = [
    make_item("a", "Capital of France?", "Paris", grading=[{"type": "contains", "answers": ["Paris"]}]),
    make_item("b", "Say hi in one word.", grading=[{"type": "constraints", "max_words": 1}]),
    make_item("c", "Explain.", grading=[{"type": "judge", "rubric": [{"criterion": "x", "points": 1}]}]),
]
RESPONSES = [
    make_response("a", "Paris", sample=0),
    make_response("a", "Rome", sample=1),
    make_response("b", "Hi"),
    make_response("b", "Hello there", sample=1),
    make_response("c", "anything"),
    make_response("zzz", "unknown item"),
    make_response("a", "", error="boom", sample=2),
]


def test_confusion_matrix_and_metrics():
    ctx, backend = judge_ctx(verdicts(True), verdicts(True), verdicts(True), verdicts(False))
    rep = compute_agreement(ITEMS, RESPONSES, ctx)
    assert (rep.tp, rep.fp, rep.fn, rep.tn) == (2, 1, 0, 1)
    assert rep.n == 4 and rep.skipped == 3
    assert rep.accuracy == 0.75
    assert rep.kappa == pytest.approx(0.5)
    assert rep.interpretation == "moderate"
    assert rep.false_accept_rate == pytest.approx(0.5)
    assert rep.false_reject_rate == pytest.approx(0.0)
    assert len(backend.prompts) == 4


def test_judge_rubrics_are_built_from_the_reference_or_the_instructions():
    ctx, backend = judge_ctx(verdicts(True), verdicts(True), verdicts(True), verdicts(False))
    compute_agreement(ITEMS, RESPONSES, ctx)
    assert "correct answer: Paris" in backend.prompts[0]
    assert "follows every instruction" in backend.prompts[2]


def test_disagreements_are_listed():
    ctx, _ = judge_ctx(verdicts(True), verdicts(True), verdicts(True), verdicts(False))
    rep = compute_agreement(ITEMS, RESPONSES, ctx)
    assert len(rep.disagreements) == 1
    d = rep.disagreements[0]
    assert (d.item_id, d.response, d.gold_pass, d.judge_pass) == ("a", "Rome", False, True)


def test_small_samples_are_flagged():
    ctx, _ = judge_ctx(verdicts(True), verdicts(True), verdicts(True), verdicts(False))
    assert any("small sample" in n for n in compute_agreement(ITEMS, RESPONSES, ctx).notes)


def test_perfect_agreement():
    ctx, _ = judge_ctx(verdicts(True), verdicts(False))
    rep = compute_agreement(ITEMS[:1], RESPONSES[:2], ctx)
    assert rep.kappa == 1.0 and rep.interpretation == "almost perfect" and rep.accuracy == 1.0
    assert not rep.disagreements


def test_judge_failures_are_skipped_and_noted():
    ctx, _ = judge_ctx(BackendError("x"), verdicts(True))
    rep = compute_agreement(ITEMS[:1], RESPONSES[:2], ctx)
    assert rep.n == 1 and rep.skipped == 1
    assert any("judge call" in n for n in rep.notes)


def test_self_judging_is_flagged():
    ctx, _ = judge_ctx(verdicts(True), verdicts(False), name="m")
    rep = compute_agreement(ITEMS[:1], RESPONSES[:2], ctx)
    assert any("self-preference" in n for n in rep.notes)


def test_all_gold_pass_note():
    ctx, _ = judge_ctx(verdicts(True))
    rep = compute_agreement(ITEMS[:1], RESPONSES[:1], ctx)
    assert any("cannot measure the judge's ability to reject" in n for n in rep.notes)


def test_negatives_test_the_judge_on_swapped_answers():
    items = [
        make_item("a", "Capital of France?", "Paris", grading=[{"type": "contains", "answers": ["Paris"]}]),
        make_item("d", "What is 2+2?", "4", grading=[{"type": "numeric"}]),
    ]
    responses = [make_response("a", "Paris"), make_response("d", "4")]
    ctx, backend = judge_ctx(verdicts(True), verdicts(True), verdicts(False), verdicts(False))
    rep = compute_agreement(items, responses, ctx, negatives=True)
    assert (rep.tp, rep.tn, rep.fp, rep.fn) == (2, 2, 0, 0)
    assert rep.n == 4 and rep.kappa == 1.0
    assert len(backend.prompts) == 4


def test_swapped_negatives_pair_each_item_with_a_different_items_response():
    rs = [make_response("a", "A!"), make_response("b", "B!"), make_response("c", "C!")]
    swapped = _swapped_negatives(rs)
    assert len(swapped) == 3
    assert all(s.model.endswith("(swapped)") for s in swapped)
    assert all(s.response != orig.response for s, orig in zip(swapped, rs))
    assert _swapped_negatives([make_response("a", "x"), make_response("a", "y")]) == []


@pytest.mark.parametrize(
    "kappa,label",
    [(-0.1, "poor"), (0.1, "slight"), (0.3, "fair"), (0.5, "moderate"), (0.7, "substantial"), (0.9, "almost perfect")],
)
def test_interpret_kappa(kappa, label):
    assert interpret_kappa(kappa) == label


def test_report_is_json_serialisable():
    ctx, _ = judge_ctx(verdicts(True), verdicts(False))
    rep = compute_agreement(ITEMS[:1], RESPONSES[:2], ctx)
    assert json.loads(json.dumps(rep.to_dict()))["kappa"] == 1.0
