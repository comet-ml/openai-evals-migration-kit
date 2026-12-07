"""Take a fresh baseline in Opik: run your model on every item and score it with every recreated grader.

    uv run baseline.py examples/support-faq --model ollama_chat/gemma3:4b --judge ollama_chat/gemma3:4b

Historical OpenAI Evals runs don't carry over, so this experiment is the first point you compare
later runs against. The sample task sends each item's "question" field to --model, with
policy.md from the export folder as context when that file exists. Replace `task` with a call
to your own app.
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import opik
from opik.evaluation import evaluate
from opik.evaluation.models import models_factory

from evalport.export import load_export
from evalport.graders import to_metric
from evalport.opik_data import dataset_items, load_dataset
from evalport.settings import load_settings


def summarize(agg: dict) -> dict:
    """Total and mean over the scores that didn't fail. Opik leaves failed scores out of its averages too."""
    scored = agg["n"] - agg["failed"]
    return {"n": agg["n"], "failed": agg["failed"], "total": round(agg["sum"], 3),
            "mean": round(agg["sum"] / scored, 3) if scored else None}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export")
    p.add_argument("--model", required=True, help="the model your app uses (LiteLLM name)")
    p.add_argument("--judge", required=True, help="the model for label_model and score_model graders")
    p.add_argument("--dataset", default=None, help="Opik dataset name (default: <eval id>)")
    p.add_argument("--project", default="openai-evals-migration")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=None)
    p.add_argument("--allow-python-graders", action="store_true",
                   help="run the code in the export's python graders on this machine (read it first)")
    args = p.parse_args()

    load_settings()
    export = load_export(args.export)
    if any("question" not in row["item"] for row in export.items):
        raise SystemExit('The sample task sends each item\'s "question" field to the model, and some items have none. '
                         "Replace `task` in baseline.py with a call to your own app.")
    policy_path = Path(args.export) / "policy.md"
    system = "You are a support assistant. Answer in one to three sentences"
    system += (", using only this policy:\n\n" + policy_path.read_text()) if policy_path.exists() else "."

    def local(name: str) -> dict:
        return {"temperature": 0, "seed": 42, "timeout": 300} if name.startswith(("ollama/", "ollama_chat/")) else {}

    # Graders first, so an export with a python grader stops here, before anything is written to Opik.
    try:
        metrics = [to_metric(c, judge=args.judge, project_name=args.project, allow_python=args.allow_python_graders,
                             **local(args.judge)) for c in export.criteria]
    except PermissionError as e:
        raise SystemExit(str(e)) from None
    dataset = load_dataset(opik.Opik(project_name=args.project), args.dataset or export.eval_def.get("id", "eval"),
                           dataset_items(export))
    app_model = models_factory.get(model_name=args.model, **local(args.model))

    def task(item: dict) -> dict:
        reply = app_model.generate_chat_completion(messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": item["question"]},
        ])
        return {"output_text": reply.get("content") or ""}

    started = time.time()
    result = evaluate(
        dataset=dataset,
        task=task,
        scoring_metrics=metrics,
        experiment_name=f"baseline-{args.model.split('/')[-1]}",
        experiment_config={"model": args.model, "judge": args.judge},
        task_threads=args.threads,
    )
    seconds = round(time.time() - started)

    totals: dict[str, dict] = {}
    rows = []
    for t in result.test_results:
        row = {"item_id": t.test_case.dataset_item_content["item_id"], "output_text": t.test_case.task_output.get("output_text"), "scores": {}}
        for s in t.score_results:
            agg = totals.setdefault(s.name, {"n": 0, "sum": 0.0, "failed": 0})
            agg["n"] += 1
            agg["failed"] += int(bool(s.scoring_failed))
            agg["sum"] += 0.0 if s.scoring_failed else float(s.value)
            row["scores"][s.name] = None if s.scoring_failed else s.value
        rows.append(row)
    rows.sort(key=lambda r: r["item_id"])
    summary = {k: summarize(v) for k, v in totals.items()}

    out = Path(args.out or f"runs/{date.today().isoformat()}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"baseline-{args.model.split('/')[-1].replace(':', '-')}.json"
    path.write_text(json.dumps({"date": date.today().isoformat(), "model": args.model, "judge": args.judge,
                                "seconds": seconds, "summary": summary, "rows": rows}, indent=2) + "\n")
    print()
    for name, s in summary.items():
        print(f"{name}: mean {s['mean']} over {s['n'] - s['failed']} scored items ({s['failed']} failed to score, left out as Opik does)")
    print(f"Saved {path}")
    opik.flush_tracker()


if __name__ == "__main__":
    main()
