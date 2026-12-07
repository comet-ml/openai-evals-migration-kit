"""Load a saved OpenAI Evals export into an Opik dataset, and list how each grader ports.

    uv run load_export.py examples/support-faq

The dataset is named after the eval's id by default, the same dataset baseline.py uses.
"""

import argparse

import opik

from evalport.export import load_export
from evalport.graders import PASS_THRESHOLD_NOTE, PORTS
from evalport.opik_data import dataset_items, load_dataset
from evalport.settings import load_settings


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("export", help="folder with eval.json and items.jsonl")
    p.add_argument("--dataset", default=None, help="Opik dataset name (default: <eval id>, as in baseline.py)")
    p.add_argument("--project", default="openai-evals-migration")
    args = p.parse_args()

    load_settings()
    export = load_export(args.export)
    dataset = load_dataset(opik.Opik(project_name=args.project), args.dataset or export.eval_def.get("id", "eval"),
                           dataset_items(export))
    print(f"Opik dataset {dataset.name!r}: {len(export.items)} items from {args.export}\n")

    ports = {(g, v): (opik_name, how) for g, v, opik_name, how, _ in PORTS}
    for c in export.criteria:
        variant = c.get("operation") or c.get("evaluation_metric") or "-"
        opik_name, how = ports.get((c["type"], variant), ("not ported", "-"))
        extra = "  (pass_threshold: " + PASS_THRESHOLD_NOTE + ")" if "pass_threshold" in c else ""
        print(f"- {c.get('name')}: {c['type']} {variant} -> {opik_name} [{how}]{extra}")


if __name__ == "__main__":
    main()
