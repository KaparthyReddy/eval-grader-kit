from __future__ import annotations

import json
from pathlib import Path

import requests

from evalkit.backends import Backend, BackendError, Generation
from evalkit.grading.base import GraderResult, GradingContext, ItemGrade
from evalkit.schema import Item, Response


class ScriptedBackend(Backend):
    """Returns queued outputs in order (an Exception in the queue is raised) and records every call."""

    def __init__(self, outputs=(), name="scripted"):
        self.outputs = list(outputs)
        self.name = name
        self.prompts: list[str] = []
        self.params: list = []

    def generate(self, prompt, params):
        self.prompts.append(prompt)
        self.params.append(params)
        if not self.outputs:
            raise BackendError("scripted backend exhausted")
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return Generation(text=out, latency_s=0.0)


class FakeResp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code = status
        self._payload = payload
        self.text = text

    @property
    def ok(self):
        return self.status_code < 400

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload

    def raise_for_status(self):
        if not self.ok:
            raise requests.exceptions.HTTPError(f"HTTP {self.status_code}")


def make_item(id="x", prompt="Question?", reference=None, grading=(), tags=()):
    return Item(id=id, prompt=prompt, reference=reference, tags=tuple(tags), grading=tuple(grading))


def make_response(item_id="x", text="", model="m", sample=0, error=None):
    return Response(item_id=item_id, response=text, model=model, sample=sample, error=error)


def verdicts(*met):
    """Judge output for a rubric with len(met) criteria."""
    return json.dumps({"criteria": [{"id": i, "met": m, "reason": f"reason {i}"} for i, m in enumerate(met, 1)]})


def judge_ctx(*outputs, name="scripted"):
    backend = ScriptedBackend(outputs, name)
    return GradingContext(judge=backend), backend


def make_grade(model="m", item_id="i", passed=True, status="graded", tags=(), dataset="d", sample=0, detail=""):
    if status == "graded":
        score = 1.0 if passed else 0.0
        results = (GraderResult("contains", score, passed, 1.0, "" if passed else (detail or "nope")),)
    elif status == "response_error":
        score, passed, results = 0.0, False, ()
    else:
        score, passed, results = None, None, ()
    return ItemGrade(
        item_id=item_id,
        model=model,
        status=status,
        score=score,
        passed=passed,
        results=results,
        sample=sample,
        dataset=dataset,
        tags=tuple(tags),
        response="resp",
        response_error="boom" if status == "response_error" else None,
    )


def write_lines(path: Path, records) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path
