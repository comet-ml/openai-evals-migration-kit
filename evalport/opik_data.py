"""Turn a saved export into Opik dataset items."""

import json
from typing import Any, Optional

import opik

from .export import SavedExport, original_result, output_text
from .graders import RESERVED_FIELDS, RESERVED_PREFIX


def _fields(item: dict) -> dict:
    """The item's own fields, with names Opik reserves stored as item__<name> (graders rename them back)."""
    return {(RESERVED_PREFIX + k if k in RESERVED_FIELDS else k): v for k, v in item.items()}


def original_label(result: dict, criterion: dict) -> Optional[str]:
    """The label a saved run gave. OpenAI's output items carry passed and score, not the label, so for a
    grader with two labels and one passing label, the label is read from passed."""
    if "label" in result:
        return result["label"]
    labels, passing = criterion.get("labels") or [], criterion.get("passing_labels") or []
    if "passed" in result and len(labels) == 2 and len(passing) == 1:
        return passing[0] if result["passed"] else next(lab for lab in labels if lab != passing[0])
    return None


def dataset_items(export: SavedExport, with_original_run: bool = False, label_grader: str | None = None) -> list[dict]:
    """One Opik dataset item per eval item: the item's own fields, plus `item_id`.

    with_original_run adds `original_output` (the saved model answer) and, for `label_grader`,
    `original_label`, so a recreated grader can re-score the old answers. Items with no saved
    answer, or no label for that grader, are left out.
    """
    # OpenAI's SDK gives datasource_item_id as an int; items.jsonl ids are often strings.
    run_by_item = {str(r.get("datasource_item_id")): r for r in export.run}
    criterion = export.criterion(label_grader) if label_grader else None
    rows = []
    for row in export.items:
        item: dict[str, Any] = {"item_id": row["id"], **_fields(row["item"])}
        if with_original_run:
            saved = run_by_item.get(str(row["id"]))
            if saved is None:
                continue
            item["original_output"] = output_text(saved)
            if criterion:
                label = original_label(original_result(saved, label_grader) or {}, criterion)
                if label is None:
                    continue
                item["original_label"] = label
        rows.append(item)
    return rows


def _key(item: dict) -> str:
    return json.dumps({k: v for k, v in item.items() if k != "id"}, sort_keys=True)


def load_dataset(client: opik.Opik, name: str, items: list[dict]) -> Any:
    """Create an Opik dataset with these items, or reuse one that already holds exactly these items.

    A dataset holding anything else is refused before anything is written to it.
    """
    dataset = client.get_or_create_dataset(name=name)
    stored = dataset.get_items()
    if not stored:
        dataset.insert(items)
    elif sorted(map(_key, stored)) != sorted(map(_key, items)):
        raise ValueError(f"Opik dataset {name!r} already holds {len(stored)} different items, not the {len(items)} "
                         "in this export. Nothing was changed. Use a new --dataset name.")
    return dataset
