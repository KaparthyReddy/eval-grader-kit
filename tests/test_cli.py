import json

import pytest
import requests
from helpers import FakeResp, ScriptedBackend, verdicts, write_lines

from evalkit.cli import main

DATASET = [
    {"id": "q1", "prompt": "Say Paris", "reference": "Paris", "tags": ["qa"], "grading": [{"type": "contains", "answers": ["Paris"]}]},
    {"id": "q2", "prompt": "Say nothing useful", "reference": "Rome", "tags": ["qa"], "grading": [{"type": "contains", "answers": ["Rome"]}]},
]
JUDGE_ITEM = {"id": "j1", "prompt": "Explain", "grading": [{"type": "judge", "rubric": [{"criterion": "x", "points": 1}]}]}


@pytest.fixture
def dataset(tmp_path):
    return write_lines(tmp_path / "ds.jsonl", DATASET)


@pytest.fixture
def responses(tmp_path, dataset):
    out = tmp_path / "runs" / "r.jsonl"
    assert main(["run", "--dataset", str(dataset), "--model", "mock", "--out", str(out)]) == 0
    return out


def test_run_and_resume(tmp_path, dataset, capsys):
    out = tmp_path / "r.jsonl"
    args = ["run", "--dataset", str(dataset), "--model", "mock", "--out", str(out)]
    assert main(args) == 0
    assert "2 generated" in capsys.readouterr().out
    assert main(args) == 0
    assert "0 generated, 2 skipped" in capsys.readouterr().out
    assert main(args + ["--fresh"]) == 0
    assert "2 generated" in capsys.readouterr().out


def test_run_with_filters_and_errors(tmp_path, dataset, capsys):
    out = tmp_path / "r.jsonl"
    assert main(["run", "--dataset", str(dataset), "--model", "mock", "--out", str(out), "--limit", "1"]) == 0
    assert "1 generated" in capsys.readouterr().out
    assert main(["run", "--dataset", str(dataset), "--model", "nope:x", "--out", str(out)]) == 2
    assert "unknown backend" in capsys.readouterr().err
    assert main(["run", "--dataset", str(tmp_path / "missing.jsonl"), "--model", "mock", "--out", str(out)]) == 2


def test_grade_summarises_the_results(tmp_path, dataset, responses, capsys):
    grades = tmp_path / "g.jsonl"
    assert main(["grade", "--dataset", str(dataset), "--responses", str(responses), "--out", str(grades)]) == 0
    out = capsys.readouterr().out
    assert "`mock`" in out and "50%" in out
    records = [json.loads(line) for line in grades.read_text(encoding="utf-8").splitlines()]
    assert {r["item_id"]: r["passed"] for r in records} == {"q1": True, "q2": False}
    assert all(r["dataset"] == "ds" for r in records)


def test_grade_requires_a_judge_for_judge_items(tmp_path, responses, capsys):
    ds = write_lines(tmp_path / "judge.jsonl", DATASET + [JUDGE_ITEM])
    assert main(["grade", "--dataset", str(ds), "--responses", str(responses), "--out", str(tmp_path / "g.jsonl")]) == 2
    assert "LLM judge" in capsys.readouterr().err


def test_grade_with_a_judge(tmp_path, responses, monkeypatch, capsys):
    ds = write_lines(tmp_path / "judge.jsonl", DATASET + [JUDGE_ITEM])
    resp = tmp_path / "judge_responses.jsonl"
    assert main(["run", "--dataset", str(ds), "--model", "mock", "--out", str(resp)]) == 0
    backend = ScriptedBackend([verdicts(True)], name="judge-model")
    monkeypatch.setattr("evalkit.commands.grade.get_backend", lambda spec, host=None: backend)
    grades = tmp_path / "g.jsonl"
    assert main(["grade", "--dataset", str(ds), "--responses", str(resp), "--out", str(grades), "--judge", "x"]) == 0
    records = {json.loads(line)["item_id"]: json.loads(line) for line in grades.read_text(encoding="utf-8").splitlines()}
    assert records["j1"]["status"] == "graded" and records["j1"]["passed"] is True
    assert records["j1"]["results"][0]["grader"] == "judge"
    assert len(backend.prompts) == 1


def test_grade_warns_about_self_judging(tmp_path, dataset, responses, monkeypatch, capsys):
    backend = ScriptedBackend([], name="mock")
    monkeypatch.setattr("evalkit.commands.grade.get_backend", lambda spec, host=None: backend)
    main(["grade", "--dataset", str(dataset), "--responses", str(responses), "--out", str(tmp_path / "g.jsonl"), "--judge", "x"])
    assert "self-preference" in capsys.readouterr().err


def test_agreement_command(tmp_path, dataset, responses, monkeypatch, capsys):
    backend = ScriptedBackend([verdicts(True), verdicts(False)], name="judge-model")
    monkeypatch.setattr("evalkit.commands.agreement.get_backend", lambda spec, host=None: backend)
    out = tmp_path / "agreement.json"
    args = ["agreement", "--dataset", str(dataset), "--responses", str(responses), "--judge", "x", "--out", str(out)]
    assert main(args) == 0
    assert "Cohen's kappa" in capsys.readouterr().out
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["accuracy"] == 1.0 and data["kappa"] == 1.0 and data["n"] == 2


def test_report_command(tmp_path, dataset, responses, capsys):
    grades = tmp_path / "g.jsonl"
    main(["grade", "--dataset", str(dataset), "--responses", str(responses), "--out", str(grades)])
    agreement = tmp_path / "agreement.json"
    agreement.write_text(
        json.dumps(
            {"judge": "j", "n": 2, "tp": 1, "fp": 0, "fn": 0, "tn": 1, "accuracy": 1.0, "accuracy_ci": [0.3, 1.0],
             "kappa": 1.0, "false_accept_rate": 0.0, "false_reject_rate": 0.0, "interpretation": "almost perfect",
             "skipped": 0, "notes": [], "disagreements": []}
        ),
        encoding="utf-8",
    )
    out = tmp_path / "report.md"
    assert main(["report", str(grades), "--agreement", str(agreement), "-o", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("# evalkit report") and "## Judge validation" in text
    assert "Report written" in capsys.readouterr().out


def test_report_on_a_missing_path(tmp_path):
    assert main(["report", str(tmp_path / "nope")]) == 2


def test_models_command(monkeypatch, capsys):
    monkeypatch.setattr(
        "evalkit.backends.ollama.requests.get",
        lambda url, timeout=None: FakeResp(200, {"models": [{"name": "llama3.2:3b"}, {"name": "qwen2.5:7b"}]}),
    )
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "ollama:llama3.2:3b" in out and "ollama:qwen2.5:7b" in out


def test_models_command_when_ollama_is_down(monkeypatch, capsys):
    def fake_get(url, timeout=None):
        raise requests.exceptions.ConnectionError()

    monkeypatch.setattr("evalkit.backends.ollama.requests.get", fake_get)
    assert main(["models"]) == 2
    assert "cannot list models" in capsys.readouterr().err


def test_version_and_missing_command(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--version"])
    assert exc.value.code == 0
    assert "evalkit 0.1.0" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        main([])
    assert exc.value.code == 2
