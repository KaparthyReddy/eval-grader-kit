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

## Example results

Two local models on the four bundled datasets (temperature 0; open-ended items judged by `ollama:llama3.1:8b`):

| Model | Pass rate (95% CI) | Mean score |
|---|---|---|
| `ollama:llama3.2:3b` | 89% (75%-96%) | 0.934 |
| `ollama:qwen2.5:7b-instruct` | 89% (75%-96%) | 0.903 |

The two models are not separable on this suite (see the paired comparison in the full report). On the 5 judge-graded open-ended items the ranking flipped when the judge prompt was fixed, so those items say more about the judge than about the models.

### How far to trust the judge

On checkable tasks (programmatic gold labels, plus swapped wrong answers as negatives) the judge agreed with gold on 94% of 128 pairs (88%-97% CI), Cohen's kappa 0.88 (almost perfect), false-accept rate 2%, false-reject rate 11%.

Before fixing the judge prompt (my own delimiters were being read as part of the response): accuracy 88%, kappa 0.77, false-reject rate 22%. The fix was designed after inspecting the first run's disagreements on the same pairs, and about half of the pairs are swapped (easy) negatives, so the improvement is indicative rather than proven.

Anything that can be checked by code is graded by code; the judge is used only for open-ended answers.
