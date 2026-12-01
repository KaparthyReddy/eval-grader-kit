from pathlib import Path

import pytest

from evalkit.grading import build_grader
from evalkit.harness import load_dataset

DATASETS = Path(__file__).resolve().parent.parent / "datasets"
pytestmark = pytest.mark.skipif(not DATASETS.exists(), reason="datasets/ not present")

NAMES = {"mini_qa": 12, "reasoning_math": 10, "instruction_following": 10, "open_ended": 5}
PROGRAMMATIC = {"exact_match", "contains", "numeric"}


def items_of(name):
    return load_dataset(DATASETS / f"{name}.jsonl")


@pytest.mark.parametrize("name,count", NAMES.items())
def test_dataset_loads_and_every_grader_spec_builds(name, count):
    items = items_of(name)
    assert len(items) == count
    for item in items:
        assert item.grading, f"{item.id} has no grading spec"
        for spec in item.grading:
            build_grader(spec)


def test_item_ids_are_unique_across_datasets():
    ids = [item.id for name in NAMES for item in items_of(name)]
    assert len(ids) == len(set(ids))


def test_reference_answers_pass_their_own_graders():
    checked = 0
    for name in NAMES:
        for item in items_of(name):
            specs = [s for s in item.grading if s["type"] in PROGRAMMATIC]
            if item.reference is None or not specs:
                continue
            for spec in specs:
                result = build_grader(spec).run(item, str(item.reference))
                assert result.passed, f"{item.id}: reference rejected ({result.detail})"
                wrong = build_grader(spec).run(item, "zzz definitely wrong")
                assert not wrong.passed, f"{item.id}: nonsense accepted"
            checked += 1
    assert checked >= 20


GOOD_AND_BAD = {
    "if-001": ("The ocean is vast and deep.", "The ocean is a very large body of salt water that covers most of the planet Earth."),
    "if-002": ("apple, banana, cherry", "Apple, Banana, Cherry"),
    "if-003": ("The sun is a bright star.", "The sun is bright and hot."),
    "if-004": ('{"name": "Ana", "age": 30}', '{"name": "Ana", "age": "thirty"}'),
    "if-005": ('{"city": "Paris", "country": "France"}', '{"city": "Paris"}'),
    "if-006": ("the first snow of winter fell quietly.", "Snow fell on the winter hills."),
    "if-007": ("Blue", "The sky is blue."),
    "if-008": (
        "A variable is a named place in memory that stores a value which a program can read and change while it runs.",
        "A variable stores data.",
    ),
    "if-009": ("- exercise daily\n- sleep well\n- eat vegetables", "- one\n- two"),
    "if-010": ("Buenos d\u00edas.", "Hola"),
}


@pytest.mark.parametrize("item_id", sorted(GOOD_AND_BAD))
def test_instruction_following_graders_separate_good_from_bad(item_id):
    item = next(i for i in items_of("instruction_following") if i.id == item_id)
    good, bad = GOOD_AND_BAD[item_id]
    assert all(build_grader(s).run(item, good).passed for s in item.grading), item_id
    assert not all(build_grader(s).run(item, bad).passed for s in item.grading), item_id


def test_four_bullets_fail_the_exactly_three_bullets_check():
    item = next(i for i in items_of("instruction_following") if i.id == "if-009")
    four = "- a\n- b\n- c\n- d"
    assert not build_grader(item.grading[0]).run(item, four).passed
