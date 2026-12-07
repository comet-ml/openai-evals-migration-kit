"""Read a saved OpenAI Evals export: the eval definition, its items and one run's output items.

OpenAI's API had no export button. If you saved these objects before Nov 30, 2026 (or kept the
JSONL you uploaded), put them in a folder like examples/support-faq:

    eval.json            the eval object (testing_criteria is the part this kit ports)
    items.jsonl          one {"id": ..., "item": {...}} per line, the rows you graded
    run_original.jsonl   optional: one output item per line from a past run, with "results"

If you saved nothing, write items.jsonl yourself from your test data and skip the run file.
"""

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

_TEMPLATE = re.compile(r"\s*(item|sample)\.([A-Za-z0-9_.]+)\s*")


@dataclass
class SavedExport:
    eval_def: dict
    items: list[dict]
    run: list[dict] = field(default_factory=list)

    @property
    def criteria(self) -> list[dict]:
        return self.eval_def.get("testing_criteria", [])

    def criterion(self, name: str) -> dict:
        for c in self.criteria:
            if c.get("name") == name:
                return c
        raise KeyError(f"no grader named {name!r}; the eval has {[c.get('name') for c in self.criteria]}")


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").split("\n") if line.strip()]


def load_export(folder: str | Path) -> SavedExport:
    folder = Path(folder)
    eval_def = json.loads((folder / "eval.json").read_text())
    if isinstance(eval_def, list):  # just the testing_criteria list
        eval_def = {"testing_criteria": eval_def}
    items = _jsonl(folder / "items.jsonl")
    for n, row in enumerate(items, 1):
        if "id" not in row or not isinstance(row.get("item"), dict):
            raise ValueError(f"items.jsonl line {n}: expected {{\"id\": ..., \"item\": {{...}}}}")
    run_path = folder / "run_original.jsonl"
    run = _jsonl(run_path) if run_path.exists() else []
    return SavedExport(eval_def=eval_def, items=items, run=run)


def output_text(output_item: dict) -> str:
    """The assistant text of a saved output item (sample.output[-1].content)."""
    messages = (output_item.get("sample") or {}).get("output") or []
    content = messages[-1].get("content", "") if messages else ""
    if isinstance(content, list):  # content parts
        content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content


def original_result(output_item: dict, grader_name: str) -> Optional[dict]:
    for r in output_item.get("results") or []:
        if r.get("name") == grader_name:
            return r
    return None


def _lookup(data: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(data, dict) and part in data:
            data = data[part]
        else:
            raise KeyError(path)
    return data


def render(template: str, item: dict, sample: dict) -> str:
    """Fill OpenAI's {{ item.x }} and {{ sample.output_text }} placeholders. Any other {{ ... }} raises, so it's never scored as text."""
    def sub(inner: str) -> str:
        t = _TEMPLATE.fullmatch(inner)
        if t is None:
            raise ValueError(f"template {'{{' + inner + '}}'!r} isn't supported: use {{{{ item.<field> }}}} or "
                             "{{ sample.<field> }} with letters, digits, _ and . only")
        source = item if t.group(1) == "item" else sample
        try:
            value = _lookup(source, t.group(2))
        except KeyError:
            raise KeyError(f"template uses {{{{ {t.group(1)}.{t.group(2)} }}}}, which this row doesn't have") from None
        return value if isinstance(value, str) else json.dumps(value)

    # A scan, not a regex: a lazy {{(.*?)}} regex takes quadratic time on a file full of unclosed "{{".
    out, pos = [], 0
    while (start := template.find("{{", pos)) != -1 and (end := template.find("}}", start + 2)) != -1:
        out += [template[pos:start], sub(template[start + 2:end])]
        pos = end + 2
    return "".join(out) + template[pos:]
