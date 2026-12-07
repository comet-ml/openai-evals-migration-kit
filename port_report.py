"""Build every OpenAI grader variant as an Opik metric, score one example, and count how each ports.

    uv run port_report.py --out results

No model and no Opik server: label_model and score_model use a scripted fake judge here.
"""

import argparse
import json
from collections import Counter
from datetime import date
from pathlib import Path

from evalport.graders import PORTS, to_metric

OUTPUT = "Annual plans get a full refund within 30 days of purchase."
ITEM = {"reference_answer": "Annual plans get a full refund if canceled within 30 days of purchase.", "must_mention": "30 days"}
TEXT = {"input": "{{ sample.output_text }}"}


class FakeJudge:
    model_name = "fake"

    def __init__(self, reply: str):
        self.reply = reply

    def generate_chat_completion(self, messages):
        return {"role": "assistant", "content": self.reply}


def criterion(grader: str, variant: str) -> tuple[dict, object]:
    if grader == "string_check":
        ref = "{{ item.reference_answer }}" if variant in ("eq", "ne") else "{{ item.must_mention }}"
        return {"type": grader, "name": f"{grader}:{variant}", "operation": variant, "reference": ref, **TEXT}, None
    if grader == "text_similarity":
        return {"type": grader, "name": f"{grader}:{variant}", "evaluation_metric": variant, "pass_threshold": 0.5,
                "reference": "{{ item.reference_answer }}", **TEXT}, None
    msgs = [{"role": "user", "content": "Reference: {{ item.reference_answer }}\nAnswer: {{ sample.output_text }}"}]
    if grader == "label_model":
        return {"type": grader, "name": grader, "input": msgs, "labels": ["correct", "incorrect"],
                "passing_labels": ["correct"]}, FakeJudge("It matches.\ncorrect")
    if grader == "score_model":
        return {"type": grader, "name": grader, "input": msgs, "range": [0, 1], "pass_threshold": 0.5}, FakeJudge("Close.\n0.8")
    if grader == "python":
        src = "def grade(sample, item):\n    return 1.0 if item['must_mention'] in sample['output_text'] else 0.0\n"
        return {"type": grader, "name": grader, "source": src}, None
    if grader == "multi":
        return {"type": grader, "name": grader, "calculate_output": "0.5 * fact + 0.5 * wording", "graders": {
            "fact": {"type": "string_check", "operation": "ilike", "reference": "{{ item.must_mention }}", **TEXT},
            "wording": {"type": "text_similarity", "evaluation_metric": "rouge_l", "reference": "{{ item.reference_answer }}", **TEXT}}}, None
    raise ValueError(grader)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="runs")
    args = p.parse_args()
    rows = []
    for grader, variant, opik_name, how, note in PORTS:
        if opik_name == "not ported":
            rows.append({"grader": grader, "variant": variant, "opik": opik_name, "ports": how, "note": note,
                         "scored": False, "scores": {}, "error": "not ported"})
            print(f"skip {grader:16} {variant:12} {how:22} not ported: {note}")
            continue
        c, judge = criterion(grader, variant)
        try:
            # allow_python: the python grader's source is the one written above, not from an export
            results = to_metric(c, judge=judge, allow_python=True, track=False).score(output_text=OUTPUT, **ITEM)
            scores = {r.name: round(r.value, 3) for r in results}
            failed = any(r.scoring_failed for r in results)
            error = next((r.reason for r in results if r.scoring_failed), None)
        except Exception as e:  # noqa: BLE001
            scores, failed, error = {}, True, f"{type(e).__name__}: {e}"
        rows.append({"grader": grader, "variant": variant, "opik": opik_name, "ports": how, "note": note,
                     "scored": not failed, "scores": scores, "error": error})
        print(f"{'ok  ' if not failed else 'FAIL'} {grader:16} {variant:12} {how:22} {scores or error}")
    counts = Counter(r["ports"] for r in rows)
    scored = sum(r["scored"] for r in rows)
    not_ported = sum(r["opik"] == "not ported" for r in rows)
    print(f"\n{len(rows)} variants: {dict(counts)}; built and scored: {scored} of {len(rows) - not_ported} ported "
          f"({not_ported} not ported)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"ports-{date.today().isoformat()}.json"
    path.write_text(json.dumps({"date": date.today().isoformat(), "variants": len(rows), "counts": dict(counts),
                                "scored": scored, "rows": rows}, indent=2) + "\n")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
