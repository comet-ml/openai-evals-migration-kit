"""The smallest complete example: two OpenAI Evals graders, rebuilt as Opik metrics, scoring a local model.

    ollama pull gemma3:4b
    uv run quickstart.py

Reads the made-up eval in examples/support-faq, turns its string_check and text_similarity
graders into Opik metrics, asks gemma3:4b (on your machine) six support questions, and logs
the scores as an Opik experiment. No API key.
"""

from pathlib import Path

import opik
from opik.evaluation import evaluate
from opik.evaluation.models import models_factory

from evalport.export import load_export
from evalport.graders import to_metric
from evalport.opik_data import dataset_items, load_dataset
from evalport.settings import load_settings

PROJECT = "openai-evals-migration-quickstart"
load_settings()

export = load_export("examples/support-faq")
policy = Path("examples/support-faq/policy.md").read_text()
dataset = load_dataset(opik.Opik(project_name=PROJECT), "support-faq-quickstart", dataset_items(export)[:6])
model = models_factory.get(model_name="ollama_chat/gemma3:4b", temperature=0, seed=42, timeout=300)


def task(item: dict) -> dict:
    reply = model.generate_chat_completion(messages=[
        {"role": "system", "content": "Answer in one to three sentences, using only this policy:\n\n" + policy},
        {"role": "user", "content": item["question"]},
    ])
    return {"output_text": reply.get("content") or ""}


graders = [c for c in export.criteria if c["type"] in ("string_check", "text_similarity")]
result = evaluate(dataset=dataset, task=task, scoring_metrics=[to_metric(c, project_name=PROJECT) for c in graders],
                  experiment_name="quickstart-gemma3-4b", task_threads=2)  # the dataset's project, PROJECT
passed = [s.value for t in result.test_results for s in t.score_results if s.name == "mentions the key fact (passed)"]
print(f"\ngemma3:4b mentioned the key fact in {sum(passed):.0f} of {len(passed)} answers.")
print(f"In Opik, open the project {PROJECT} > Experiments > quickstart-gemma3-4b to read each answer and score.")
opik.flush_tracker()
