from evalkit.grading.textutil import (
    FENCE,
    count_sentences,
    count_words,
    extract_json,
    extract_numbers,
    normalize,
    phrase_pattern,
)


def test_normalize_strips_case_punctuation_and_whitespace():
    assert normalize("  **Paris!**  ") == "paris"
    assert normalize("\u201cBuenos   d\u00edas.\u201d") == "buenos d\u00edas"


def test_normalize_can_keep_case_and_punctuation():
    assert normalize("Paris.", case_sensitive=True, strip_punctuation=False) == "Paris."


def test_phrase_pattern_respects_word_boundaries():
    assert phrase_pattern("0").search("0\u00b0C")
    assert not phrase_pattern("0").search("10")
    assert not phrase_pattern("Au").search("Auckland")
    assert phrase_pattern("co2").search("Carbon dioxide (CO2).")
    assert phrase_pattern("Paris", case_sensitive=True).search("paris") is None


def test_counts():
    assert count_words("Don't stop-believing, ok?") == 3
    assert count_words("") == 0
    assert count_sentences("One. Two! Three?") == 3
    assert count_sentences("") == 0
    assert count_sentences("no punctuation") == 1


def test_extract_json_plain_fenced_and_embedded():
    assert extract_json('{"a": 1}') == {"a": 1}
    assert extract_json(f'Sure!\n{FENCE}json\n{{"a": 2}}\n{FENCE}') == {"a": 2}
    assert extract_json('Here you go: {"a": 3} hope that helps') == {"a": 3}
    assert extract_json("[1, 2]") == [1, 2]
    assert extract_json("no json here") is None


def test_extract_json_strict_rejects_embedded_json():
    assert extract_json('x {"a": 1}', strict=True) is None
    assert extract_json('{"a": 1}', strict=True) == {"a": 1}
    assert extract_json(f'{FENCE}json\n{{"a": 1}}\n{FENCE}', strict=True) == {"a": 1}


def test_extract_numbers():
    assert extract_numbers("It costs $1,024.50 or 36%.") == [1024.5, 36.0]
    assert extract_numbers("-5 and 3-4") == [-5.0, 3.0, 4.0]
    assert extract_numbers("none") == []
