# OpenAI Evals migration kit

OpenAI shut down the Evals API and dashboard, Datasets and graders for eval workflows on Nov 30, 2026. Past runs don't carry over, and OpenAI's migration guide recreates evals by hand, so work from what you saved: the eval definitions, the rows you graded and any run output you kept. This kit rebuilds OpenAI's grader types as [Opik](https://github.com/comet-ml/opik) metrics, re-validates the LLM judge you recreate, and takes a fresh baseline. It runs on your laptop with Ollama and self-hosted Opik, with no API key.

| OpenAI grader | Opik metric in this kit | How it ports |
|---|---|---|
| `string_check` `eq` | `Equals(case_sensitive=True)` | one to one (Opik's default ignores case; OpenAI's doesn't) |
| `string_check` `ne` | `1 - Equals(case_sensitive=True)` | small wrapper |
| `string_check` `like`, `ilike` | `Contains` (case-sensitive for `like`) | one to one |
| `text_similarity` `bleu`, `gleu`, `meteor`, `rouge_1`, `rouge_2`, `rouge_l` | `SentenceBLEU`, `GLEU`, `METEOR`, `ROUGE` | one to one (OpenAI doesn't publish its settings, so numbers can differ slightly) |
| `text_similarity` `rouge_3`, `rouge_4`, `rouge_5` | `rouge_score` library | small wrapper (Opik's `ROUGE` stops at `rouge2` and `rougeL`) |
| `text_similarity` `fuzzy_match` | `LevenshteinRatio` | no direct equivalent (OpenAI doesn't say which ratio it used) |
| `text_similarity` `cosine` | not ported | no direct equivalent (needs an embedding model; OpenAI doesn't say which one) |
| `label_model` | `LabelJudge` on any LiteLLM model | no direct equivalent: a new judge model, so re-validate it |
| `score_model` | `ScoreJudge` on any LiteLLM model | no direct equivalent: re-validate it |
| `python` | `PythonGrader` runs your `grade(sample, item)` | small wrapper (runs in your process, with your packages) |
| `multi` | `MultiGrader` evaluates `calculate_output` | small wrapper |
| `pass_threshold`, `passing_labels` | an extra `<name> (passed)` score, 1 or 0 | none of the Opik metrics used here takes a pass threshold |

`endpoint` graders call your own service: wrap that call in an Opik metric. Fine-tuning graders are out of scope.

## What one run found (Dec 6, 2026)

On the made-up sample eval (24 support questions; the "original" labels were written by hand to stand in for an OpenAI run), one trial per answer:

| Recreated `label_model` judge | Agrees with the original labels | Cohen's kappa |
|---|---|---|
| `gpt-oss:20b` (Ollama) | 23 of 24 | 0.91 |
| `gemma3:4b` (Ollama) | 22 of 24 | 0.83 |

Both judges passed the same wrong answer: it added a claim ("past invoices can be reissued") that the reference doesn't contradict but the policy doesn't support. Given the policy and an instruction to reject anything it doesn't say, both judges matched all 24 labels. On 24 new answers (`examples/support-faq-heldout`) the same change did much less: `gemma3:4b` went from 24 to 23 and `gpt-oss:20b` from 23 to 24. Of 19 grader variants, 9 port to an Opik built-in, 6 need a small wrapper and 4 have no direct equivalent (one of them, `cosine`, isn't ported). Details and the baseline are in [`results/results.md`](results/results.md).

## Quickstart

Needs [uv](https://docs.astral.sh/uv/), [Ollama](https://ollama.com/download) and an Opik to log to: [self-hosted](https://www.comet.com/docs/opik/self-host/local_deployment?utm_source=github&utm_medium=referral&utm_campaign=openai-evals-migration-kit&utm_content=readme) (free, runs on your laptop) or a [free Opik Cloud account](https://www.comet.com/signup?from=llm&utm_source=github&utm_medium=referral&utm_campaign=openai-evals-migration-kit&utm_content=readme).

```bash
git clone https://github.com/comet-ml/openai-evals-migration-kit.git
cd openai-evals-migration-kit
uv sync
uv run opik configure          # once: point it at your Opik (local or cloud)
ollama pull gemma3:4b          # 3.4 GB
uv run quickstart.py
```

It reads the made-up eval in `examples/support-faq`, rebuilds its `string_check` and `text_similarity` graders as Opik metrics, asks `gemma3:4b` six support questions and logs the scores as an Opik experiment in the project `openai-evals-migration-quickstart`.

## The three steps

### 1. Recreate your graders

Put what you have in a folder shaped like `examples/support-faq`:

- `eval.json`: the eval object, or at least its `testing_criteria` list. If you only have the grader settings in a notebook or in code, paste them in. The `{{ item.* }}` and `{{ sample.output_text }}` templates work as they did on OpenAI.
- `items.jsonl`: one `{"id": "...", "item": {...}}` per line, the rows you graded.
- `run_original.jsonl` (optional): output items from a past run, each with the model's answer under `sample.output`, its `datasource_item_id` matching an `id` in `items.jsonl`, and the grader results under `results`. A result's `label` is used when it's there; OpenAI's output items carry only `passed`, which gives the label for a grader with two labels. You need this for step 2. If you didn't save runs, label 20 to 50 answers yourself in the same shape; step 2 leaves out the items you didn't label and says how many.

```bash
uv run load_export.py examples/support-faq
```

This creates the Opik dataset (named after the eval's `id`, the same dataset step 3 uses) and prints how each of your graders ports. Step 2 makes its own dataset, `<eval id>-original-run`, because it also holds the old answers and labels. In your own code:

```python
from evalport.graders import to_metric

metrics = [to_metric(c, judge="ollama_chat/gpt-oss:20b") for c in eval_def["testing_criteria"]]
```

Each metric takes your item's fields plus `output_text` (what your task returns) and returns the grader's score, plus `<name> (passed)` when the grader had a pass rule.

### 2. Re-validate the LLM judge

A recreated `label_model` or `score_model` grader runs on a different model with a different prompt wrapper, so its verdicts can change even when your app didn't. Before you trust a `label_model` judge, re-score the old run's answers and compare with the old labels (the script handles `label_model` only; for `score_model`, compare old and new scores yourself):

```bash
uv run revalidate_judge.py examples/support-faq --judge ollama_chat/gemma3:4b
```

It runs the recreated judge on every saved answer as an Opik experiment, prints how often it agreed with the original labels (with Cohen's kappa) and lists each answer where they differ. The score in Opik's summary table above that line is the share of answers the judge passed, not agreement. If agreement is low, change the judge model or prompt and run it again. For a fuller check of a judge against human labels, and for pinning a local judge to its exact weights, see [pin-your-llm-judge](https://github.com/comet-ml/pin-your-llm-judge).

### 3. Take a fresh baseline

```bash
uv run baseline.py examples/support-faq --model ollama_chat/gemma3:4b --judge ollama_chat/gemma3:4b
```

It runs the model on every item and scores each answer with every recreated grader, as one Opik experiment. That experiment is the point later runs are compared against. The sample task sends each item's `question` field to `--model`, with `policy.md` from the export folder as context when that file exists; it stops with a message if an item has no `question`. Replace `task` in `baseline.py` with a call to your own app.

## What OpenAI's guide says, and what this adds

OpenAI's [migration guide](https://developers.openai.com/cookbook/examples/evaluation/moving-from-openai-evals-to-promptfoo) recreates evals by hand, says a new run is separate from past runs, and warns that "any manually recreated grader, especially an LLM-as-a-judge grader, should be validated before you rely on it for regression decisions". This kit does that check and reports a number for it, ports every grader type in one function, and keeps OpenAI's template syntax so grader settings can be pasted as they are.

## After the baseline: score production traffic

OpenAI's log-based evals graded stored completions. In Opik, the same judge can run on production traces as an [online evaluation rule](https://www.comet.com/docs/opik/production/online-evaluation/rules?utm_source=github&utm_medium=referral&utm_campaign=openai-evals-migration-kit&utm_content=readme). `pin-your-llm-judge` has a script that adds one with a local Ollama model.

## Gotchas

- **Opik's `Equals` and `Contains` ignore case by default.** OpenAI's `eq` and `like` don't. The kit sets `case_sensitive=True` where OpenAI's grader was case-sensitive.
- **Plain-text labels, not structured output.** OpenAI's `label_model` used structured output. Not every Ollama model supports it, so `LabelJudge` asks for the label on its own line and reads the last whole-word match ("incorrect" never counts as "correct"). A reply with no label is a failed score, not a pass.
- **`python` graders run in your process, so they're off until you say so.** OpenAI ran them in a sandbox with no network and a fixed package list. Here their `source` runs with your files, keys and network, so an `eval.json` from someone else could do anything you can. `baseline.py` stops on a `python` grader; read its source, then add `--allow-python-graders` (in code, `to_metric(c, allow_python=True)`).
- **`calculate_output` is evaluated safely.** Numbers, grader names, `+ - * /`, `^` (power, also `**`) and `min`, `max`, `abs`, `floor`, `ceil`, `exp`, `sqrt`, `log`, `round` only.
- **Opik reserves some item field names** (`id`, `trace_id`, `span_id`, `source`, `description`, `evaluators`, `execution_policy`). The kit stores such a field as `item__<name>` in the Opik dataset and renames it back before grading, so `{{ item.id }}` still works.
- **Templates other than `{{ item.<field> }}` and `{{ sample.<field> }}`** (letters, digits, `_` and `.`) are an error, not text: `{{ item.expected-answer }}` gives a failed score.
- **METEOR downloads NLTK's wordnet** the first time it runs.
- **What leaves your machine:** your items and answers go to the `--model` and `--judge` you name and to the Opik you configured. On top of that, LiteLLM fetches its model price list from GitHub when it starts (`LITELLM_LOCAL_MODEL_COST_MAP=True` skips it) and the Opik SDK sends its own error reports to Sentry (`OPIK_SENTRY_ENABLE=false` turns that off).
- **Give a laptop judge time.** Local judges get a 300-second timeout, and the scripts run two items at a time. Run one judge at a time: Ollama holds a second model's calls until the first is unloaded.

## Files

| File | What it is |
|---|---|
| `quickstart.py` | Two graders, six questions, one Opik experiment |
| `load_export.py` | Loads a saved export into an Opik dataset and lists how each grader ports |
| `revalidate_judge.py` | Re-scores the old run's answers with the recreated judge and compares labels |
| `baseline.py` | Runs your model and every recreated grader as one Opik experiment |
| `port_report.py` | Builds every grader variant and scores one example (no model, no Opik) |
| `evalport/graders.py` | The grader ports (`to_metric`, `PORTS`) |
| `evalport/export.py` | Reads the export folder and fills OpenAI's templates |
| `examples/support-faq/` | A made-up eval: 24 support questions, a policy, four graders and one saved run with hand-written labels |
| `examples/support-faq-with-policy/` | The same eval, with the policy also given to the `label_model` judge |
| `examples/support-faq-heldout/`, `examples/support-faq-heldout-with-policy/` | 24 new answers for testing a changed judge, without and with the policy |
| `results/` | The saved runs behind the numbers here, and `results.md` |
| `results/with-policy/` | The re-validation runs on `examples/support-faq-with-policy` |
| `tests/` | Offline tests on a scripted fake judge: `uv run pytest` |

Tested with Opik 2.2.155 (SDK and self-hosted server), LiteLLM 1.105.7, Ollama 0.40.16 and Python 3.12 on an M2 Max, Dec 6 and 7, 2026.

Questions or a wrong date: [open an issue](https://github.com/comet-ml/openai-evals-migration-kit/issues).

## License

Apache 2.0. The sample eval in `examples/support-faq` is made up for this kit.
