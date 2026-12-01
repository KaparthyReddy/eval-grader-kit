from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any

from ..backends import Backend, GenerationParams
from ..schema import Item

GRADE_SCHEMA = "evalkit.grade.v1"

GRADED = "graded"
RESPONSE_ERROR = "response_error"  # the model produced nothing: counts as a failure
GRADER_ERROR = "grader_error"      # a grader failed or its spec is invalid: excluded from rates
NO_GRADER = "no_grader"            # the item has no (weighted) graders: excluded from rates
UNKNOWN_ITEM = "unknown_item"      # the response matches no dataset item: excluded from rates
SCORED_STATUSES = (GRADED, RESPONSE_ERROR)


class GraderError(ValueError):
    """A grader spec is invalid, or a grader could not produce a verdict."""


@dataclass(frozen=True)
class GraderResult:
    grader: str
    score: float  # normalised to 0..1
    passed: bool
    weight: float = 1.0
    detail: str = ""
    error: str | None = None  # set when the grader itself failed (not the response)
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "GraderResult":
        return cls(
            grader=str(d["grader"]),
            score=float(d["score"]),
            passed=bool(d["passed"]),
            weight=float(d.get("weight", 1.0)),
            detail=str(d.get("detail", "")),
            error=d.get("error"),
            meta=dict(d.get("meta") or {}),
        )


@dataclass(frozen=True)
class ItemGrade:
    """The grade for one response (evalkit.grade.v1)."""

    item_id: str
    model: str
    status: str
    score: float | None
    passed: bool | None
    results: tuple[GraderResult, ...] = ()
    sample: int = 0
    run_id: str = ""
    dataset: str = ""
    tags: tuple[str, ...] = ()
    response: str = ""
    response_error: str | None = None
    schema: str = GRADE_SCHEMA

    @property
    def scored(self) -> bool:
        return self.status in SCORED_STATUSES

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ItemGrade":
        for key in ("item_id", "model", "status"):
            if key not in d:
                raise ValueError(f"grade record is missing '{key}'")
        schema = d.get("schema", GRADE_SCHEMA)
        if schema != GRADE_SCHEMA:
            raise ValueError(f"unsupported grade schema {schema!r} (expected {GRADE_SCHEMA!r})")
        score = d.get("score")
        return cls(
            item_id=str(d["item_id"]),
            model=str(d["model"]),
            status=str(d["status"]),
            score=None if score is None else float(score),
            passed=d.get("passed"),
            results=tuple(GraderResult.from_dict(r) for r in d.get("results") or ()),
            sample=int(d.get("sample", 0)),
            run_id=str(d.get("run_id", "")),
            dataset=str(d.get("dataset", "")),
            tags=tuple(d.get("tags") or ()),
            response=str(d.get("response", "")),
            response_error=d.get("response_error"),
            schema=schema,
        )


@dataclass(frozen=True)
class GradingContext:
    """Shared resources for graders. `judge` is only needed by LLM-judge graders."""

    judge: Backend | None = None
    judge_params: GenerationParams = field(
        default_factory=lambda: GenerationParams(temperature=0.0, seed=0, timeout=180.0, json_mode=True)
    )


class Grader(ABC):
    type: str = ""
    allowed_keys: frozenset = frozenset()

    def __init__(self, spec: dict, ctx: GradingContext | None = None) -> None:
        self.spec = spec
        self.ctx = ctx
        unknown = set(spec) - {"type", "weight", "label"} - set(self.allowed_keys)
        if unknown:
            raise GraderError(
                f"{self.type}: unknown option(s) {sorted(unknown)}; allowed: {sorted(self.allowed_keys)}"
            )
        try:
            self.weight = float(spec.get("weight", 1.0))
        except (TypeError, ValueError):
            raise GraderError(f"{self.type}: weight must be a number") from None
        if self.weight < 0:
            raise GraderError(f"{self.type}: weight must not be negative")

    @abstractmethod
    def grade(self, item: Item, response: str) -> GraderResult:
        ...

    def result(self, score: float, passed: bool, detail: str = "", **meta: Any) -> GraderResult:
        return GraderResult(self.type, float(score), bool(passed), self.weight, detail, None, meta)

    def run(self, item: Item, response: str) -> GraderResult:
        """Grade without ever raising: failures become results with `error` set."""
        try:
            return self.grade(item, response)
        except Exception as e:  # noqa: BLE001 - one bad grader must not abort a whole grading run
            message = str(e) if isinstance(e, GraderError) else f"{type(e).__name__}: {e}"
            return GraderResult(self.type, 0.0, False, self.weight, "", message)


GRADERS: dict[str, type[Grader]] = {}


def register_grader(name: str):
    def decorator(cls: type[Grader]) -> type[Grader]:
        cls.type = name
        GRADERS[name] = cls
        return cls

    return decorator


def build_grader(spec: dict, ctx: GradingContext | None = None) -> Grader:
    kind = spec.get("type")
    cls = GRADERS.get(kind)
    if cls is None:
        raise GraderError(f"unknown grader type {kind!r}; available: {sorted(GRADERS)}")
    return cls(spec, ctx)
