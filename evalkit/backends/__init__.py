from .base import Backend, BackendError, Generation, GenerationParams
from .mock import MockBackend
from .ollama import DEFAULT_HOST, OllamaBackend


def get_backend(spec: str, host: str | None = None) -> Backend:
    """Build a backend from a spec like 'ollama:llama3.2:3b' or 'mock'."""
    kind, _, rest = spec.partition(":")
    if kind == "ollama":
        if not rest:
            raise ValueError("the ollama backend needs a model, e.g. ollama:llama3.2:3b")
        return OllamaBackend(rest, host or DEFAULT_HOST)
    if kind == "mock":
        return MockBackend(name=spec)
    raise ValueError(f"unknown backend {spec!r}; use ollama:<model> or mock")


__all__ = [
    "Backend",
    "BackendError",
    "Generation",
    "GenerationParams",
    "MockBackend",
    "OllamaBackend",
    "get_backend",
]
