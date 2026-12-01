from __future__ import annotations

import time

import requests

from .base import Backend, BackendError, Generation, GenerationParams

DEFAULT_HOST = "http://localhost:11434"


class OllamaBackend(Backend):
    """Talks to a local Ollama server (free; no API keys)."""

    def __init__(self, model: str, host: str = DEFAULT_HOST) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.name = f"ollama:{model}"

    def generate(self, prompt: str, params: GenerationParams) -> Generation:
        messages = []
        if params.system:
            messages.append({"role": "system", "content": params.system})
        messages.append({"role": "user", "content": prompt})

        options: dict = {"temperature": params.temperature}
        if params.seed is not None:
            options["seed"] = params.seed
        if params.max_tokens is not None:
            options["num_predict"] = params.max_tokens

        payload = {"model": self.model, "messages": messages, "stream": False, "options": options}
        if params.json_mode:
            payload["format"] = "json"

        start = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json=payload,
                timeout=params.timeout,
            )
        except requests.exceptions.ConnectionError as e:
            raise BackendError(f"cannot reach Ollama at {self.host}; start it with `ollama serve`") from e
        except requests.exceptions.Timeout as e:
            raise BackendError(f"Ollama timed out after {params.timeout:.0f}s") from e
        latency = time.perf_counter() - start

        if resp.status_code == 404:
            raise BackendError(f"model {self.model!r} not found; check `ollama list` or run `ollama pull {self.model}`")
        if not resp.ok:
            raise BackendError(f"Ollama returned HTTP {resp.status_code}: {resp.text[:200]}")
        try:
            data = resp.json()
        except ValueError as e:
            raise BackendError("Ollama returned invalid JSON") from e

        text = (data.get("message") or {}).get("content", "")
        raw = {k: data[k] for k in ("eval_count", "prompt_eval_count", "total_duration") if k in data}
        return Generation(text=text, latency_s=latency, raw=raw)

    def installed_models(self) -> list[str]:
        try:
            resp = requests.get(f"{self.host}/api/tags", timeout=10)
            resp.raise_for_status()
        except requests.exceptions.RequestException as e:
            raise BackendError(f"cannot list models from {self.host}: {e}") from e
        return [m["name"] for m in resp.json().get("models", [])]
