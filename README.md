# eval-grader-kit

A lightweight **model-evaluation harness** and an **automated grading pipeline** for AI systems. Free and local: it runs on [Ollama](https://ollama.com) models, with no paid APIs.

- **Harness**: run any model over a JSONL dataset with retries, resume and per-response metadata. Output is a `responses.jsonl` file.
- **Grading pipeline**: grade responses (from this harness or any other system) with programmatic graders and a rubric-based LLM judge, combined with weights.
- **Judge validation**: measure how well the LLM judge agrees with programmatic gold labels (accuracy and Cohen's kappa), so you know how far to trust it.

## Quickstart

```bash
pip install -e ".[dev]"
evalkit run   --dataset datasets/mini_qa.jsonl --model ollama:llama3.2:3b --out runs/qa_3b.jsonl
evalkit grade --dataset datasets/mini_qa.jsonl --responses runs/qa_3b.jsonl --out grades/qa_3b.jsonl
evalkit report grades/ -o report.md
```

## Dataset format

One JSON object per line:

```json
{"id": "qa-001", "prompt": "...", "reference": "Paris", "tags": ["qa"],
 "grading": [{"type": "contains", "answers": ["Paris"], "weight": 1.0}]}
```

Grader types: `exact_match`, `contains`, `regex`, `numeric`, `json_fields`, `constraints`, `judge` (rubric scored by a local LLM).

## Response format (`evalkit.response.v1`)

`item_id`, `response`, `model` are required; `run_id`, `sample`, `prompt`, `latency_s`, `error`, `params` are optional. Anything that can emit that JSONL can be graded.
