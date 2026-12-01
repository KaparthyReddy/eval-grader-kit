import pytest
import requests
from helpers import FakeResp

from evalkit.backends import BackendError, GenerationParams, MockBackend, OllamaBackend, get_backend


def test_get_backend_specs():
    b = get_backend("ollama:llama3.2:3b")
    assert isinstance(b, OllamaBackend) and b.model == "llama3.2:3b" and b.name == "ollama:llama3.2:3b"
    assert get_backend("ollama:x", host="http://h:1/").host == "http://h:1"
    assert get_backend("mock").name == "mock"
    with pytest.raises(ValueError, match="needs a model"):
        get_backend("ollama:")
    with pytest.raises(ValueError, match="unknown backend"):
        get_backend("nope:x")


def test_generation_params_default_to_plain_text():
    assert GenerationParams().json_mode is False


def test_mock_backend_lookup_default_and_echo():
    p = GenerationParams()
    assert MockBackend(responses={"q": "a"}).generate("q", p).text == "a"
    assert MockBackend(default="d").generate("q", p).text == "d"
    assert MockBackend().generate("echo me", p).text == "echo me"


def test_mock_backend_failures():
    backend = MockBackend(fail_first=1)
    with pytest.raises(BackendError):
        backend.generate("q", GenerationParams())
    assert backend.generate("q", GenerationParams()).text == "q"
    assert backend.calls == 2


def test_ollama_request_payload(monkeypatch):
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured.update(url=url, json=json, timeout=timeout)
        return FakeResp(200, {"message": {"content": "hi"}, "eval_count": 5, "ignored": 1})

    monkeypatch.setattr("evalkit.backends.ollama.requests.post", fake_post)
    params = GenerationParams(temperature=0.5, seed=7, max_tokens=50, system="S", json_mode=True, timeout=9.0)
    gen = OllamaBackend("llama3.2:3b").generate("hello", params)

    assert gen.text == "hi" and gen.raw == {"eval_count": 5}
    assert captured["url"].endswith("/api/chat") and captured["timeout"] == 9.0
    body = captured["json"]
    assert body["model"] == "llama3.2:3b" and body["stream"] is False
    assert body["messages"] == [{"role": "system", "content": "S"}, {"role": "user", "content": "hello"}]
    assert body["options"] == {"temperature": 0.5, "seed": 7, "num_predict": 50}
    assert body["format"] == "json"


def test_ollama_omits_optional_fields_by_default(monkeypatch):
    captured = {}

    def fake_post(url, json=None, timeout=None):
        captured["json"] = json
        return FakeResp(200, {"message": {"content": "x"}})

    monkeypatch.setattr("evalkit.backends.ollama.requests.post", fake_post)
    OllamaBackend("m").generate("q", GenerationParams(seed=None))
    body = captured["json"]
    assert "format" not in body
    assert body["options"] == {"temperature": 0.0}
    assert body["messages"] == [{"role": "user", "content": "q"}]


@pytest.mark.parametrize(
    "response,message",
    [
        (FakeResp(404), "not found"),
        (FakeResp(500, text="oops"), "HTTP 500"),
        (FakeResp(200, payload=None), "invalid JSON"),
    ],
)
def test_ollama_http_errors(monkeypatch, response, message):
    monkeypatch.setattr("evalkit.backends.ollama.requests.post", lambda *a, **k: response)
    with pytest.raises(BackendError, match=message):
        OllamaBackend("m").generate("q", GenerationParams())


@pytest.mark.parametrize(
    "exc,message",
    [(requests.exceptions.ConnectionError(), "cannot reach"), (requests.exceptions.Timeout(), "timed out")],
)
def test_ollama_network_errors(monkeypatch, exc, message):
    def fake_post(*a, **k):
        raise exc

    monkeypatch.setattr("evalkit.backends.ollama.requests.post", fake_post)
    with pytest.raises(BackendError, match=message):
        OllamaBackend("m").generate("q", GenerationParams())


def test_installed_models(monkeypatch):
    monkeypatch.setattr(
        "evalkit.backends.ollama.requests.get",
        lambda url, timeout=None: FakeResp(200, {"models": [{"name": "a"}, {"name": "b"}]}),
    )
    assert OllamaBackend("m").installed_models() == ["a", "b"]


def test_installed_models_errors(monkeypatch):
    def fake_get(url, timeout=None):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr("evalkit.backends.ollama.requests.get", fake_get)
    with pytest.raises(BackendError, match="cannot list models"):
        OllamaBackend("m").installed_models()
