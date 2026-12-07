"""Re-validate a recreated LLM judge: re-score the old run's answers and compare with the old labels.

    uv run revalidate_judge.py examples/support-faq --judge ollama_chat/gemma3:4b

The original run's answers are scored again by the recreated label_model grader, as an Opik
experiment, and each new label is compared with the label OpenAI's grader gave. If they disagree
often, fix the judge (prompt or model) before you trust a new baseline. It handles label_model
graders only; for a score_model grader, compare the old and new scores yourself. For a deeper check of a
judge against human labels, see github.com/comet-ml/pin-your-llm-judge.
"""

import argparse
import json
import time
from datetime import date
from pathlib import Path

import opik
from opik.evaluation import evaluate

from evalport.agreement import compare
from evalport.export import load_export
from evalport.graders import LabelJudge, to_metric
from evalport.opik_data import dataset_items, load_dataset
from evalport.settings import load_settings


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export")
    p.add_argument("--judge", required=True, help="LiteLLM model name, such as ollama_chat/gemma3:4b")
    p.add_argument("--grader", help="name of the label_model grader (default: the first one)")
    p.add_argument("--dataset", default=None, help="Opik dataset name (default: <eval name>-original-run)")
    p.add_argument("--project", default="openai-evals-migration")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--out", default=None, help="folder for the results file (default: runs/<date>)")
    args = p.parse_args()

    load_settings()
    export = load_export(args.export)
    criterion = export.criterion(args.grader) if args.grader else next((c for c in export.criteria if c["type"] == "label_model"), None)
    if criterion is None or criterion["type"] != "label_model":
        raise SystemExit("revalidate_judge.py re-checks a label_model grader; this eval has none by that name.")
    items = dataset_items(export, with_original_run=True, label_grader=criterion["name"])
    skipped = len(export.items) - len(items)
    if not items:
        raise SystemExit(f"No item has a saved answer and a label for {criterion['name']!r} in run_original.jsonl.")
    if skipped:
        print(f"Left out {skipped} of {len(export.items)} items with no saved answer or no label for {criterion['name']!r}.")
    name = args.dataset or f"{export.eval_def.get('id', 'eval')}-original-run"
    dataset = load_dataset(opik.Opik(project_name=args.project), name, items)

    local = args.judge.startswith(("ollama/", "ollama_chat/"))
    metric = to_metric(criterion, judge=args.judge, project_name=args.project,
                       **({"temperature": 0, "seed": 42, "timeout": 300} if local else {}))
    assert isinstance(metric, LabelJudge)

    started = time.time()
    result = evaluate(
        dataset=dataset,
        task=lambda item: {"output_text": item["original_output"]},
        scoring_metrics=[metric],
        experiment_name=f"revalidate-{Path(args.export).name}-{criterion['name']}-{args.judge.split('/')[-1]}",
        experiment_config={"judge": args.judge, "grader": criterion["name"], "original_model": criterion.get("model")},
        task_threads=args.threads,
    )
    seconds = round(time.time() - started)

    rows = []
    for t in result.test_results:
        content = t.test_case.dataset_item_content
        main_score = next(s for s in t.score_results if s.name == metric.name)
        label = None if main_score.scoring_failed else (main_score.metadata or {}).get("label")
        rows.append({"item_id": content["item_id"], "question": content.get("question", ""), "original_label": content["original_label"],
                     "recreated_label": label, "reason": main_score.reason})
    rows.sort(key=lambda r: r["item_id"])
    summary = compare([r["original_label"] for r in rows], [r["recreated_label"] for r in rows])

    out = Path(args.out or f"runs/{date.today().isoformat()}")
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"revalidation-{Path(args.export).name}-{args.judge.split('/')[-1].replace(':', '-')}.json"
    path.write_text(json.dumps({"date": date.today().isoformat(), "judge": args.judge, "grader": criterion["name"],
                                "original_model": criterion.get("model"), "seconds": seconds, "summary": summary,
                                "rows": rows}, indent=2) + "\n")
    print("\nThe score in the table above is the share of answers the judge passed, not its agreement with the original labels.")
    print(f"{args.judge} agreed with the original labels on {summary['agree']} of {summary['n']} answers "
          f"(kappa {summary['kappa']}, {summary['missing']} with no label). Changes: {summary['changes'] or 'none'}")
    for r in rows:
        if r["original_label"] != r["recreated_label"]:
            print(f"  {r['item_id']}: {r['original_label']} -> {r['recreated_label']}  {r['question']}")
    print(f"Saved {path}")
    opik.flush_tracker()


if __name__ == "__main__":
    main()
