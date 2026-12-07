# Results, Dec 6, 2026

One run of each step, on an M2 Max laptop with Ollama 0.40.16, self-hosted Opik 2.2.155 and the made-up eval in `examples/support-faq` (24 support questions, four graders). The original run's answers and labels in that sample were written by hand to stand in for an OpenAI Evals run; they are not OpenAI's output. Every number below comes from the JSON file named next to it.

## How the grader types port (`ports-2026-12-07.json`)

19 grader variants (the OpenAI SDK's `text_similarity` lists 11 metrics, `cosine` included), each built as an Opik metric and scored on one example with no model and no server:

| How it ports | Variants | Which |
|---|---|---|
| One to one (an Opik built-in) | 9 | `string_check` `eq`, `like`, `ilike`; `text_similarity` `bleu`, `gleu`, `meteor`, `rouge_1`, `rouge_2`, `rouge_l` |
| Small wrapper | 6 | `string_check` `ne`; `rouge_3`, `rouge_4`, `rouge_5`; `python`; `multi` |
| No direct equivalent | 4 | `fuzzy_match`; `cosine` (not ported: needs an embedding model); `label_model`; `score_model` |

Built and scored: 18 of the 18 ported variants. On top of that, none of the Opik metrics used here takes a pass threshold for `pass_threshold` or `passing_labels`: the kit adds a `(passed)` score. (`ports-2026-12-06.json` is the earlier run, before `cosine` was listed; the other 18 rows are identical.)

Predictions written before the run: 9 one to one, 6 wrappers, 4 with no direct equivalent out of 19. The counts match; the 4th "no direct equivalent" is `cosine`, not `pass_threshold` as predicted.

## Re-validating the recreated `label_model` judge (`revalidation-*.json`)

The recreated judge re-scored the 24 saved answers. Temperature 0, seed 42, one trial per answer.

| Judge | Agrees with the original labels | Cohen's kappa | Labels that changed | Time |
|---|---|---|---|---|
| `gemma3:4b` | 22 of 24 | 0.83 | 2 (one each way) | 19 s |
| `gpt-oss:20b` | 23 of 24 | 0.91 | 1 (incorrect to correct) | 50 s |

Predicted: 19 of 24 for `gemma3:4b` and 22 of 24 for `gpt-oss:20b`. Both did better than predicted.

- **Both judges passed the same wrong answer.** Item 21 adds "Past invoices can be reissued with it too", which the policy doesn't say. The original label was "incorrect"; both recreated judges called it "correct" because the extra claim doesn't contradict the reference. A judge that only sees the reference can't catch an added claim; give it the source policy, or add a code check for it.
- **`gemma3:4b` failed a right answer.** Item 10 ("SSO is on Business and Enterprise, not on Team") matches the reference; `gemma3:4b` read it as the opposite.
- **With the policy (`with-policy/revalidation-*.json`, `examples/support-faq-with-policy`):** on 2026-12-07 both judges matched 24 of 24 labels when the judge also got the policy (`gemma3:4b` was 22 and `gpt-oss:20b` 23 without), one trial per answer.

## New answers the changes never saw (`heldout/`, 2026-12-07)

The policy and the stricter instruction were chosen after reading the misses above, so those 24 answers can't test them. `examples/support-faq-heldout` and `examples/support-faq-heldout-with-policy` hold 24 new questions and answers (14 labeled correct, 10 incorrect), written without looking at either judge's results and run once per setup.

| Judge | First 24, before | First 24, after | New 24, before | New 24, after |
|---|---|---|---|---|
| `gemma3:4b` | 22 | 24 | 24 | 23 |
| `gpt-oss:20b` | 23 | 24 | 23 | 24 |

- `gpt-oss:20b` without the policy passed `heldout_19`, which adds a claim the policy doesn't cover (invoices are emailed to the account owner).
- `gemma3:4b` with the policy failed `heldout_23`, a correct handoff worded differently from the reference.
- One answer either way is too little to say the change helps.

## Fresh baseline (`baseline-gemma3-4b.json`)

`gemma3:4b` answered all 24 questions from the policy, scored by every recreated grader (the `label_model` judge was also `gemma3:4b`, so it graded its own answers). 37 seconds.

| Grader | Result |
|---|---|
| mentions the key fact (`string_check` `ilike`) | 20 of 24 |
| close to the reference (`text_similarity` `rouge_l`, pass at 0.35) | 15 of 24 passed; mean 0.44 |
| consistent with the reference (`label_model`) | 20 of 24 |
| fact and wording (`multi`, 0.7 fact + 0.3 fuzzy) | mean 0.75 |

Predicted 18 of 24 on the key-fact check; it was 20.

**With the fixed judge (`with-policy/baseline-gemma3-4b.json`, 2026-12-07):** same command on `examples/support-faq-with-policy`. Key fact 20 of 24, close to the reference 15 of 24 (mean 0.44), the judge 19 of 24, fact and wording mean 0.75.

## Quickstart

`quickstart.py` ran once and logged its experiment to local Opik (project `openai-evals-migration-quickstart`). It saves no results file, so its score isn't reported here.
