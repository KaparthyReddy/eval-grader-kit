from __future__ import annotations

from .base import Backend, BackendError, Generation, GenerationParams


class MockBackend(Backend):
    """Deterministic offline backend for tests and demos.

    Looks the prompt up in `responses`; otherwise returns `default`, or echoes the prompt.
    `fail_first` makes the first N calls raise, to exercise retry logic.
    """

    def __init__(
        self,
        responses: dict[str, str] | None = None,
        default: str | None = None,
        fail_first: int = 0,
        name: str = "mock",
    ) -> None:
        self.responses = dict(responses or {})
        self.default = default
        self.name = name
        self.calls = 0
        self._failures_left = fail_first

    def generate(self, prompt: str, params: GenerationParams) -> Generation:
        self.calls += 1
        if self._failures_left > 0:
            self._failures_left -= 1
            raise BackendError("simulated failure")
        fallback = self.default if self.default is not None else prompt
        return Generation(text=self.responses.get(prompt, fallback), latency_s=0.0)
