import pytest
from helpers import make_item, write_lines

from evalkit.backends import BackendError, GenerationParams, MockBackend
from evalkit.harness import load_dataset, load_responses, run_evaluation
from evalkit.io import read_jsonl

ITEMS = [make_item("a", "p1"), make_item("b", "p2")]


def run(items, backend, out, **kw):
    return run_evaluation(items, backend, out, sleep=lambda s: None, **kw)


# dataset loading
def record(**kw):
    return {"id": "a", "prompt": "p", "grading": [{"type": "contains", "answers": ["x"]}], **kw}


def test_load_dataset_filters_and_limits(tmp_path):
    path = write_lines(tmp_path / "d.jsonl", [record(id="a", tags=["t1"]), record(id="b", tags=["t2"]), record(id="c", tags=["t1"])])
    assert [i.id for i in load_dataset(path)] == ["a", "b", "c"]
    assert [i.id for i in load_dataset(path, tags=["t1"])] == ["a", "c"]
    assert [i.id for i in load_dataset(path, limit=2)] == ["a", "b"]


def test_load_dataset_errors_name_the_line(tmp_path):
    path = write_lines(tmp_path / "d.jsonl", [record(id="a"), record(id="a")])
    with pytest.raises(ValueError, match=r"d\.jsonl:2: duplicate item id"):
        load_dataset(path)
    path = write_lines(tmp_path / "e.jsonl", [{"id": "a"}])
    with pytest.raises(ValueError, match=r"e\.jsonl:1: .*prompt"):
        load_dataset(path)
    path = write_lines(tmp_path / "f.jsonl", [{"id": "a", "prompt": "p", "grading": "nope"}])
    with pytest.raises(ValueError, match="grading"):
        load_dataset(path)


def test_load_dataset_rejects_empty_selections(tmp_path):
    path = write_lines(tmp_path / "d.jsonl", [record(tags=["t1"])])
    with pytest.raises(ValueError, match="no items selected"):
        load_dataset(path, tags=["other"])


# runner
def test_run_writes_one_response_per_item(tmp_path):
    out = tmp_path / "r.jsonl"
    summary = run(ITEMS, MockBackend(responses={"p1": "A1"}, default="other"), out)
    assert (summary.total, summary.generated, summary.skipped, summary.errors) == (2, 2, 0, 0)
    responses = load_responses(out)
    assert [(r.item_id, r.response) for r in responses] == [("a", "A1"), ("b", "other")]
    assert all(r.model == "mock" and r.run_id and r.ok for r in responses)
    assert responses[0].prompt == "p1" and responses[0].params["temperature"] == 0.0


def test_transient_failures_are_retried_with_backoff(tmp_path):
    sleeps = []
    backend = MockBackend(fail_first=2, default="ok")
    summary = run_evaluation(ITEMS, backend, tmp_path / "r.jsonl", retries=2, backoff=1.0, sleep=sleeps.append)
    assert summary.errors == 0
    assert sleeps == [1.0, 2.0]
    assert backend.calls == 4


def test_persistent_failures_are_recorded_not_raised(tmp_path):
    out = tmp_path / "r.jsonl"
    summary = run(ITEMS, MockBackend(fail_first=100), out, retries=0, max_consecutive_errors=100)
    assert summary.errors == 2
    responses = load_responses(out)
    assert all(not r.ok and r.error == "simulated failure" and r.response == "" for r in responses)


def test_run_aborts_after_too_many_consecutive_failures(tmp_path):
    out = tmp_path / "r.jsonl"
    items = [make_item(f"i{n}", f"p{n}") for n in range(5)]
    with pytest.raises(BackendError, match="aborting after 3"):
        run(items, MockBackend(fail_first=100), out, retries=0, max_consecutive_errors=3)
    assert len(read_jsonl(out)) == 3


def test_resume_retries_only_what_failed(tmp_path):
    out = tmp_path / "r.jsonl"
    items = [make_item(n, f"p{n}") for n in "abc"]
    first = run(items, MockBackend(fail_first=1, default="ok"), out, retries=0)
    assert first.errors == 1

    second = run(items, MockBackend(default="ok"), out)
    assert (second.generated, second.skipped, second.errors) == (1, 2, 0)
    responses = load_responses(out)
    assert len(responses) == 3 and all(r.ok for r in responses)
    assert len(read_jsonl(out)) == 4


def test_resume_is_per_model(tmp_path):
    out = tmp_path / "r.jsonl"
    run(ITEMS, MockBackend(name="a"), out)
    second = run(ITEMS, MockBackend(name="b"), out)
    assert second.skipped == 0 and second.generated == 2
    assert len(load_responses(out)) == 4


def test_fresh_run_overwrites(tmp_path):
    out = tmp_path / "r.jsonl"
    run(ITEMS, MockBackend(), out)
    run(ITEMS, MockBackend(), out, resume=False)
    assert len(read_jsonl(out)) == 2


def test_multiple_samples_use_distinct_seeds(tmp_path):
    out = tmp_path / "r.jsonl"
    run(ITEMS, MockBackend(), out, samples=2)
    responses = load_responses(out)
    assert len(responses) == 4
    assert sorted({r.sample for r in responses}) == [0, 1]
    assert all(r.params["seed"] == r.sample for r in responses)


def test_seed_none_is_preserved(tmp_path):
    out = tmp_path / "r.jsonl"
    run(ITEMS, MockBackend(), out, params=GenerationParams(seed=None))
    assert all(r.params["seed"] is None for r in load_responses(out))


def test_progress_counts_include_skipped_units(tmp_path):
    out = tmp_path / "r.jsonl"
    run(ITEMS[:1], MockBackend(), out)
    calls = []
    run(ITEMS, MockBackend(), out, progress=lambda done, total, r: calls.append((done, total, r.item_id)))
    assert calls == [(2, 2, "b")]


def test_samples_must_be_positive(tmp_path):
    with pytest.raises(ValueError):
        run(ITEMS, MockBackend(), tmp_path / "r.jsonl", samples=0)
