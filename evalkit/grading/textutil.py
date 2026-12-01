from __future__ import annotations

import json
import re
import unicodedata

FENCE = "`" * 3
_STRIP_CHARS = " \t\r\n\"'`\u201c\u201d\u2018\u2019.,;:!?()[]{}*_"
_WORD_RE = re.compile(r"\w+(?:['\u2019-]\w+)*")
_NUMBER_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text)


def normalize(text: str, *, case_sensitive: bool = False, strip_punctuation: bool = True) -> str:
    """Canonical form for lenient comparison: NFC, collapsed whitespace, optional case/punctuation folding."""
    t = nfc(text).strip()
    if not case_sensitive:
        t = t.casefold()
    t = re.sub(r"\s+", " ", t)
    if strip_punctuation:
        t = t.strip(_STRIP_CHARS)
    return t


def phrase_pattern(term: str, case_sensitive: bool = False) -> re.Pattern:
    """Match `term` as a whole word/phrase ('0' matches '0°C' but not '10'; 'Au' not 'Auckland')."""
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(r"(?<!\w)" + re.escape(nfc(term)) + r"(?!\w)", flags)


def count_words(text: str) -> int:
    return len(_WORD_RE.findall(text))


def count_sentences(text: str) -> int:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return len([p for p in parts if p.strip()])


def non_empty_lines(text: str) -> list[str]:
    return [line for line in text.splitlines() if line.strip()]


def extract_numbers(text: str) -> list[float]:
    """All numbers in `text` in order of appearance ('$1,024.50' -> 1024.5, '36%' -> 36)."""
    numbers = []
    for match in _NUMBER_RE.finditer(text):
        try:
            numbers.append(float(match.group().replace(",", "")))
        except ValueError:
            continue
    return numbers


def extract_json(text: str, strict: bool = False):
    """Parse JSON from model output: a fenced block, the whole text, or (unless strict) an embedded value."""
    s = text.strip()
    candidates = []
    fence = re.search(re.escape(FENCE) + r"(?:json)?\s*(.*?)" + re.escape(FENCE), s, re.DOTALL | re.IGNORECASE)
    if fence:
        candidates.append(fence.group(1).strip())
    candidates.append(s)

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    if strict:
        return None

    decoder = json.JSONDecoder()
    for candidate in candidates:
        for match in re.finditer(r"[{\[]", candidate):
            try:
                value, _ = decoder.raw_decode(candidate[match.start():])
                return value
            except json.JSONDecodeError:
                continue
    return None
