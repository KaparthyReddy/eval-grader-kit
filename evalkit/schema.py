from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

RESPONSE_SCHEMA = "evalkit.response.v1"


@dataclass(frozen=True)
class Item:
    """One evaluation item: a prompt, an optional reference answer and grading specs."""

    id: str
    prompt: str
    reference: Any = None
    tags: tuple[str, ...] = ()
    grading: tuple[dict, ...] = ()
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "Item":
        for key in ("id", "prompt"):
            if not isinstance(d.get(key), str) or not d[key].strip():
                raise ValueError(f"item needs a non-empty string '{key}'")
        grading = d.get("grading") or []
        if not isinstance(grading, list) or not all(isinstance(g, dict) and "type" in g for g in grading):
            raise ValueError(f"item {d['id']!r}: 'grading' must be a list of objects that each have a 'type'")
        return cls(
            id=d["id"],
            prompt=d["prompt"],
            reference=d.get("reference"),
            tags=tuple(d.get("tags") or ()),
            grading=tuple(grading),
            meta=dict(d.get("meta") or {}),
        )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "prompt": self.prompt,
            "reference": self.reference,
            "tags": list(self.tags),
            "grading": list(self.grading),
            "meta": self.meta,
        }


@dataclass(frozen=True)
class Response:
    """One model response to one item (the unit that gets graded)."""

    item_id: str
    response: str
    model: str
    run_id: str = ""
    sample: int = 0
    prompt: str = ""
    latency_s: float = 0.0
    error: str | None = None
    params: dict = field(default_factory=dict)
    schema: str = RESPONSE_SCHEMA

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Response":
        for key in ("item_id", "response", "model"):
            if key not in d:
                raise ValueError(f"response record is missing '{key}'")
        schema = d.get("schema", RESPONSE_SCHEMA)
        if schema != RESPONSE_SCHEMA:
            raise ValueError(f"unsupported response schema {schema!r} (expected {RESPONSE_SCHEMA!r})")
        return cls(
            item_id=str(d["item_id"]),
            response="" if d["response"] is None else str(d["response"]),
            model=str(d["model"]),
            run_id=str(d.get("run_id", "")),
            sample=int(d.get("sample", 0)),
            prompt=str(d.get("prompt", "")),
            latency_s=float(d.get("latency_s", 0.0)),
            error=d.get("error"),
            params=dict(d.get("params") or {}),
            schema=schema,
        )
