from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field


class BackendError(RuntimeError):
    """The backend could not produce a response (connection, timeout, unknown model...)."""


@dataclass(frozen=True)
class GenerationParams:
    temperature: float = 0.0
    max_tokens: int | None = None
    seed: int | None = 0
    system: str | None = None
    timeout: float = 120.0
    json_mode: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Generation:
    text: str
    latency_s: float
    raw: dict = field(default_factory=dict)


class Backend(ABC):
    name: str = "backend"

    @abstractmethod
    def generate(self, prompt: str, params: GenerationParams) -> Generation:
        ...
