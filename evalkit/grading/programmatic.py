from __future__ import annotations

import re

from ..schema import Item
from .base import Grader, GraderError, GraderResult, register_grader
from .textutil import (
    count_sentences,
    count_words,
    extract_json,
    extract_numbers,
    nfc,
    non_empty_lines,
    normalize,
    phrase_pattern,
)


def _answers(spec: dict, item: Item, kind: str) -> list[str]:
    answers = spec.get("answers")
    if answers is None:
        if item.reference is None:
            raise GraderError(f"{kind} needs 'answers' in the spec or a reference on the item")
        answers = [str(item.reference)]
    if isinstance(answers, str):
        answers = [answers]
    if not isinstance(answers, list) or not answers or not all(isinstance(a, str) and a.strip() for a in answers):
        raise GraderError(f"{kind}: 'answers' must be a non-empty list of non-empty strings")
    return answers


@register_grader("exact_match")
class ExactMatch(Grader):
    """Response equals one of the answers after normalising case, whitespace and edge punctuation."""

    allowed_keys = frozenset({"answers", "case_sensitive", "strip_punctuation"})

    def grade(self, item: Item, response: str) -> GraderResult:
        answers = _answers(self.spec, item, self.type)
        cs = bool(self.spec.get("case_sensitive", False))
        sp = bool(self.spec.get("strip_punctuation", True))
        got = normalize(response, case_sensitive=cs, strip_punctuation=sp)
        ok = any(got == normalize(a, case_sensitive=cs, strip_punctuation=sp) for a in answers)
        detail = "matched" if ok else f"expected one of {answers}, got {got[:80]!r}"
        return self.result(1.0 if ok else 0.0, ok, detail)


@register_grader("contains")
class Contains(Grader):
    """Response contains the answer(s) as whole words/phrases (case-insensitive by default)."""

    allowed_keys = frozenset({"answers", "mode", "case_sensitive", "must_not_contain"})

    def __init__(self, spec: dict, ctx=None) -> None:
        super().__init__(spec, ctx)
        if spec.get("mode", "any") not in ("any", "all"):
            raise GraderError("contains: mode must be 'any' or 'all'")
        forbidden = spec.get("must_not_contain", [])
        if not isinstance(forbidden, list) or not all(isinstance(t, str) and t for t in forbidden):
            raise GraderError("contains: 'must_not_contain' must be a list of non-empty strings")

    def grade(self, item: Item, response: str) -> GraderResult:
        answers = _answers(self.spec, item, self.type)
        cs = bool(self.spec.get("case_sensitive", False))
        text = nfc(response)
        hits = [a for a in answers if phrase_pattern(a, cs).search(text)]
        need = len(answers) if self.spec.get("mode", "any") == "all" else 1
        found_forbidden = [t for t in self.spec.get("must_not_contain", []) if phrase_pattern(t, cs).search(text)]
        ok = len(hits) >= need and not found_forbidden
        if ok:
            detail = f"found {hits}"
        elif found_forbidden:
            detail = f"contains forbidden {found_forbidden}"
        else:
            detail = f"none of {answers} found" if need == 1 else f"found {hits}, needed all of {answers}"
        return self.result(1.0 if ok else 0.0, ok, detail)


@register_grader("regex")
class Regex(Grader):
    allowed_keys = frozenset({"pattern", "flags", "mode"})

    def __init__(self, spec: dict, ctx=None) -> None:
        super().__init__(spec, ctx)
        pattern = spec.get("pattern")
        if not isinstance(pattern, str) or not pattern:
            raise GraderError("regex needs a non-empty 'pattern'")
        flags = 0
        for ch in str(spec.get("flags", "")):
            if ch not in "ims":
                raise GraderError(f"regex: unknown flag {ch!r} (use i, m or s)")
            flags |= {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}[ch]
        self.mode = spec.get("mode", "search")
        if self.mode not in ("search", "fullmatch"):
            raise GraderError("regex: mode must be 'search' or 'fullmatch'")
        try:
            self.rx = re.compile(pattern, flags)
        except re.error as e:
            raise GraderError(f"regex: invalid pattern: {e}") from e

    def grade(self, item: Item, response: str) -> GraderResult:
        matcher = self.rx.fullmatch if self.mode == "fullmatch" else self.rx.search
        ok = matcher(response) is not None
        return self.result(1.0 if ok else 0.0, ok, "pattern matched" if ok else "pattern did not match")


@register_grader("numeric")
class Numeric(Grader):
    """Compares a number extracted from the response (the last one by default) to the expected answer."""

    allowed_keys = frozenset({"answer", "tolerance", "rel_tolerance", "position"})

    def __init__(self, spec: dict, ctx=None) -> None:
        super().__init__(spec, ctx)
        self.position = spec.get("position", "last")
        if self.position not in ("last", "first", "any"):
            raise GraderError("numeric: position must be 'last', 'first' or 'any'")
        try:
            self.tolerance = float(spec.get("tolerance", 0.0))
            self.rel_tolerance = float(spec.get("rel_tolerance", 0.0))
        except (TypeError, ValueError):
            raise GraderError("numeric: tolerance values must be numbers") from None
        if self.tolerance < 0 or self.rel_tolerance < 0:
            raise GraderError("numeric: tolerances must not be negative")

    def _target(self, item: Item) -> float:
        if "answer" in self.spec:
            try:
                return float(self.spec["answer"])
            except (TypeError, ValueError):
                raise GraderError("numeric: 'answer' must be a number") from None
        if item.reference is None:
            raise GraderError("numeric needs 'answer' in the spec or a numeric reference on the item")
        numbers = extract_numbers(str(item.reference))
        if len(numbers) != 1:
            raise GraderError(f"numeric: reference {item.reference!r} is not a single number")
        return numbers[0]

    def grade(self, item: Item, response: str) -> GraderResult:
        target = self._target(item)
        numbers = extract_numbers(response)
        if not numbers:
            return self.result(0.0, False, "no number found in the response")
        candidates = {"last": numbers[-1:], "first": numbers[:1], "any": numbers}[self.position]
        slack = max(self.tolerance, self.rel_tolerance * abs(target))
        ok = any(abs(v - target) <= slack + 1e-12 for v in candidates)
        shown = ", ".join(f"{v:g}" for v in candidates)
        return self.result(1.0 if ok else 0.0, ok, f"found {shown}; expected {target:g}")


def _equal(a, b, ignore_case: bool) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if ignore_case and isinstance(a, str) and isinstance(b, str):
        return a.casefold() == b.casefold()
    return a == b


@register_grader("json_fields")
class JsonFields(Grader):
    """The response contains a JSON object with the required keys/values."""

    allowed_keys = frozenset({"required", "required_keys", "forbid_extra", "ignore_case", "strict"})

    def __init__(self, spec: dict, ctx=None) -> None:
        super().__init__(spec, ctx)
        self.required = spec.get("required") or {}
        self.required_keys = spec.get("required_keys") or []
        if not isinstance(self.required, dict) or not isinstance(self.required_keys, list):
            raise GraderError("json_fields: 'required' must be an object and 'required_keys' a list")
        if not self.required and not self.required_keys:
            raise GraderError("json_fields needs 'required' and/or 'required_keys'")

    def grade(self, item: Item, response: str) -> GraderResult:
        obj = extract_json(response, strict=bool(self.spec.get("strict", False)))
        if not isinstance(obj, dict):
            return self.result(0.0, False, "no JSON object found in the response")
        ignore_case = bool(self.spec.get("ignore_case", False))
        problems = []
        for key, expected in self.required.items():
            if key not in obj:
                problems.append(f"missing key {key!r}")
            elif not _equal(obj[key], expected, ignore_case):
                problems.append(f"{key!r}: expected {expected!r}, got {obj[key]!r}")
        for key in self.required_keys:
            if key not in obj:
                problems.append(f"missing key {key!r}")
        if self.spec.get("forbid_extra"):
            extra = set(obj) - set(self.required) - set(self.required_keys)
            if extra:
                problems.append(f"unexpected keys {sorted(extra)}")
        ok = not problems
        return self.result(1.0 if ok else 0.0, ok, "all fields correct" if ok else "; ".join(problems))


@register_grader("constraints")
class Constraints(Grader):
    """Format checks: length bounds, required/forbidden words, case. All checks must pass."""

    BOUNDS = (
        "min_words", "max_words", "min_chars", "max_chars",
        "min_sentences", "max_sentences", "min_lines", "max_lines",
    )
    allowed_keys = frozenset(
        BOUNDS + ("must_include", "must_not_include", "all_lowercase", "all_uppercase", "case_sensitive")
    )

    def __init__(self, spec: dict, ctx=None) -> None:
        super().__init__(spec, ctx)
        for key in self.BOUNDS:
            value = spec.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                raise GraderError(f"constraints: '{key}' must be a non-negative integer")
        for key in ("must_include", "must_not_include"):
            value = spec.get(key)
            if value is not None and (not isinstance(value, list) or not all(isinstance(t, str) and t for t in value)):
                raise GraderError(f"constraints: '{key}' must be a list of non-empty strings")
        if not any(k in spec for k in self.allowed_keys if k != "case_sensitive"):
            raise GraderError("constraints needs at least one check, e.g. max_words or must_include")

    def grade(self, item: Item, response: str) -> GraderResult:
        spec = self.spec
        text = response.strip()
        cs = bool(spec.get("case_sensitive", False))
        checks: list[tuple[str, bool, str]] = []

        measured = {
            "words": count_words(text),
            "chars": len(text),
            "sentences": count_sentences(text),
            "lines": len(non_empty_lines(text)),
        }
        for unit, value in measured.items():
            low, high = spec.get(f"min_{unit}"), spec.get(f"max_{unit}")
            if low is not None:
                checks.append((f"min_{unit}", value >= low, f"{value} {unit} (min {low})"))
            if high is not None:
                checks.append((f"max_{unit}", value <= high, f"{value} {unit} (max {high})"))
        for term in spec.get("must_include") or []:
            checks.append((f"include:{term}", bool(phrase_pattern(term, cs).search(text)), f"missing '{term}'"))
        for term in spec.get("must_not_include") or []:
            checks.append((f"exclude:{term}", not phrase_pattern(term, cs).search(text), f"contains forbidden '{term}'"))
        if spec.get("all_lowercase"):
            checks.append(("all_lowercase", text == text.lower(), "not all lowercase"))
        if spec.get("all_uppercase"):
            checks.append(("all_uppercase", text == text.upper(), "not all uppercase"))

        failed = [message for _, passed, message in checks if not passed]
        ok = not failed
        detail = f"all {len(checks)} checks passed" if ok else "failed: " + "; ".join(failed)
        return self.result(1.0 if ok else 0.0, ok, detail, checks={name: passed for name, passed, _ in checks})
