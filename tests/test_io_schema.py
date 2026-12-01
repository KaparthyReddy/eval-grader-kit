import pytest

from evalkit.io import append_jsonl, iter_jsonl, read_jsonl, write_jsonl
from evalkit.schema import Item, Response


def test_iter_jsonl_skips_blank_lines_and_reports_line_numbers(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert list(iter_jsonl(p)) == [(1, {"a": 1}), (3, {"a": 2})]


def test_iter_jsonl_errors(tmp_path):
    p = tmp_path / "bad.jsonl"
    p.write_text('{"a": 1}\n{oops}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"bad\.jsonl:2: invalid JSON"):
        read_jsonl(p)
    p.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected a JSON object"):
        read_jsonl(p)


def test_write_and_append(tmp_path):
    p = write_jsonl(tmp_path / "deep" / "x.jsonl", [{"a": 1}])
    append_jsonl(p, {"a": 2})
    write_jsonl(p, [{"a": 3}], append=True)
    assert read_jsonl(p) == [{"a": 1}, {"a": 2}, {"a": 3}]
    write_jsonl(p, [{"b": 1}])
    assert read_jsonl(p) == [{"b": 1}]


def test_non_ascii_text_is_preserved(tmp_path):
    p = write_jsonl(tmp_path / "x.jsonl", [{"t": "buenos d\u00edas"}])
    assert "d\u00edas" in p.read_text(encoding="utf-8")
    assert read_jsonl(p) == [{"t": "buenos d\u00edas"}]


def test_item_from_dict():
    item = Item.from_dict({"id": "a", "prompt": "p", "grading": [{"type": "contains"}], "tags": ["t"], "reference": 5})
    assert item.id == "a" and item.tags == ("t",) and item.reference == 5
    assert Item.from_dict(item.to_dict()) == item
    assert Item.from_dict({"id": "a", "prompt": "p"}).grading == ()


@pytest.mark.parametrize(
    "bad,match",
    [
        ({"prompt": "p"}, "'id'"),
        ({"id": "a", "prompt": "  "}, "'prompt'"),
        ({"id": "a", "prompt": "p", "grading": "x"}, "grading"),
        ({"id": "a", "prompt": "p", "grading": [{"answers": []}]}, "grading"),
    ],
)
def test_item_validation(bad, match):
    with pytest.raises(ValueError, match=match):
        Item.from_dict(bad)


def test_response_round_trip_and_ok():
    r = Response(item_id="a", response="x", model="m", sample=2, latency_s=1.5, params={"seed": 1})
    assert Response.from_dict(r.to_dict()) == r
    assert r.ok
    assert not Response(item_id="a", response="", model="m", error="boom").ok


def test_response_validation():
    with pytest.raises(ValueError, match="missing 'model'"):
        Response.from_dict({"item_id": "a", "response": "x"})
    with pytest.raises(ValueError, match="unsupported response schema"):
        Response.from_dict({"item_id": "a", "response": "x", "model": "m", "schema": "other"})
    assert Response.from_dict({"item_id": "a", "response": None, "model": "m"}).response == ""
