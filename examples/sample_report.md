# evalkit report

74 graded records, 2 models.

## Leaderboard

| # | Model | Scored | Pass rate (95% CI) | Mean score (95% CI) | Response errors | Ungraded |
|---|---|---|---|---|---|---|
| 1 | `ollama:llama3.2:3b` | 37 | 89% (75%-96%) | 0.934 [0.864, 0.986] | 0 | 0 |
| 2 | `ollama:qwen2.5:7b-instruct` | 37 | 89% (75%-96%) | 0.903 [0.808, 0.973] | 0 | 0 |

## By dataset

| Model | instruction_following | mini_qa | open_ended | reasoning_math |
|---|---|---|---|---|
| `ollama:llama3.2:3b` | 10/10 | 12/12 | 1/5 | 10/10 |
| `ollama:qwen2.5:7b-instruct` | 10/10 | 12/12 | 2/5 | 9/10 |

## By tag

| Model | arithmetic | explain | format | geography | geometry | health | history | instruction | json | keywords | length | literature | math | open | percent | programming | qa | ratio | science | statistics | summary | translation | word-problem |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ollama:llama3.2:3b` | 3/3 | 0/1 | 3/3 | 5/5 | 1/1 | 1/1 | 1/1 | 10/10 | 2/2 | 1/1 | 3/3 | 1/1 | 10/10 | 1/5 | 2/2 | 0/1 | 12/12 | 1/1 | 5/6 | 1/1 | 0/1 | 1/1 | 2/2 |
| `ollama:qwen2.5:7b-instruct` | 3/3 | 1/1 | 3/3 | 5/5 | 1/1 | 0/1 | 1/1 | 10/10 | 2/2 | 1/1 | 3/3 | 1/1 | 9/10 | 2/5 | 2/2 | 0/1 | 12/12 | 0/1 | 6/6 | 1/1 | 0/1 | 1/1 | 2/2 |

## By grader

| Model | constraints | contains | exact_match | json_fields | judge | numeric | regex |
|---|---|---|---|---|---|---|---|
| `ollama:llama3.2:3b` | 5/5 | 12/12 | 1/1 | 2/2 | 1/5 | 10/10 | 2/2 |
| `ollama:qwen2.5:7b-instruct` | 5/5 | 12/12 | 1/1 | 2/2 | 2/5 | 9/10 | 2/2 |

## Head-to-head

| A | B | Shared items | A wins/B wins/ties | Score diff A-B (95% CI) | Sign-test p | Verdict |
|---|---|---|---|---|---|---|
| `ollama:llama3.2:3b` | `ollama:qwen2.5:7b-instruct` | 37 | 2/2/33 | +0.031 [-0.024, +0.105] | 1.00 | no clear difference |

Wins compare per-item pass rates. The score difference is a paired bootstrap over shared items, and a verdict is given only when its 95% interval excludes zero.

## Example failures

**`ollama:llama3.2:3b`**

- `open_ended:open-001`: 2/5 points; unmet: Explains that shorter (blue) wavelengths scatter more than longer ones; Is concise (at most about 4 sentences) and factually accurate (response: 'The sky appears blue due to a phenomenon called Rayleigh scattering, where short')
- `open_ended:open-002`: 1/4 points; unmet: States that lists are mutable and tuples are immutable; Mentions a consequence or use case (e.g. hashability, fixed records, performance) (response: 'In Python, a list and a tuple are both data structures that can store multiple v')
- `open_ended:open-004`: 2/4 points; unmet: Mentions the glass slipper and/or the prince finding her; Uses 3 sentences or fewer (response: 'Cinderella is a classic fairy tale about a young woman who is treated poorly by ')
- `open_ended:open-005`: 2/5 points; unmet: Uses simple language or a child-friendly analogy; Avoids unexplained technical jargon (response: 'Imagine you have a lemonade stand, and you want to sell lemonade to people who w')

**`ollama:qwen2.5:7b-instruct`**

- `open_ended:open-002`: 0/4 points; unmet: States that lists are mutable and tuples are immutable; Mentions a consequence or use case (e.g. hashability, fixed records, performance); Is accurate and uses at most 4 sentences (response: 'In Python, both lists and tuples are used to store collections of items. The pri')
- `open_ended:open-003`: 2/4 points; unmet: Gives two distinct benefits of exercise (response: 'Regular exercise offers numerous benefits for both physical and mental health. H')
- `open_ended:open-004`: 2/4 points; unmet: Mentions that Cinderella is mistreated by her stepmother and/or stepsisters; Uses 3 sentences or fewer (response: 'Cinderella, a kind-hearted young woman, lives with her wicked stepmother and ste')
- `reasoning_math:math-007`: found 36; expected 9 (response: 'To find out how many eggs are needed for 36 muffins, we can set up a proportion ')

## Judge validation

| Metric | Value |
|---|---|
| Judge | `ollama:llama3.1:8b` |
| Pairs compared | 128 |
| Accuracy vs gold (95% CI) | 94% (88%-97%) |
| Cohen's kappa | 0.88 (almost perfect) |
| False-accept rate (judge passes a gold fail) | 2% |
| False-reject rate (judge fails a gold pass) | 11% |
| Skipped | 0 |

**Disagreements**

- `math-007` (ollama:qwen2.5:7b-instruct): gold fail, judge pass. The response states that 9 eggs are needed for 36 muffins.
- `if-003` (ollama:llama3.2:3b): gold pass, judge fail. The response is a single sentence.
- `if-006` (ollama:llama3.2:3b): gold pass, judge fail. The response is written entirely in lowercase letters.
- `if-008` (ollama:llama3.2:3b): gold pass, judge fail. The response is within the specified word limit of 15-40 words.
- `if-002` (ollama:qwen2.5:7b-instruct): gold pass, judge fail. The response includes extra words and is not a comma-separated list.
- `if-006` (ollama:qwen2.5:7b-instruct): gold pass, judge fail. The response is written entirely in lowercase letters.
- `if-001` (ollama:llama3.2:3b (swapped)): gold pass, judge fail. The response does not follow any instruction related to writing a sentence about the ocean.
- `if-001` (ollama:qwen2.5:7b-instruct (swapped)): gold pass, judge fail. The response does not follow any instruction related to writing a sentence about the ocean.

## Method notes

- An item passes when every weighted grader passes; its score is the weighted mean of grader scores.
- A response error (the model produced nothing) counts as a failure. Grader errors, unknown items and items without graders are excluded from rates and listed under Grading problems.
- Pass rates use Wilson intervals; mean scores use a bootstrap over records.
- LLM-judge results are only as trustworthy as the judge validation shows.
