"""Offline tests: a scripted fake judge, no API key, no Opik server."""

import json
import math
import shutil

import pytest

import baseline
from evalport import graders
from evalport.agreement import compare
from evalport.export import SavedExport, load_export, render
from evalport.graders import PORTS, calculate, parse_label, to_metric
from evalport.opik_data import dataset_items, load_dataset

SAMPLE = "examples/support-faq"


class FakeJudge:
    """Replies from a script, in order, and records what it was asked."""

    model_name = "fake-judge"

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.asked = []

    def generate_chat_completion(self, messages):
        self.asked.append(messages)
        return {"role": "assistant", "content": self.replies.pop(0)}


def scores(metric, output_text, **item):
    return {r.name: r.value for r in metric.score(output_text=output_text, **item)}


def test_sample_export_loads():
    export = load_export(SAMPLE)
    assert len(export.items) == 24 and len(export.run) == 24
    assert [c["type"] for c in export.criteria] == ["string_check", "text_similarity", "label_model", "multi"]
    rows = dataset_items(export, with_original_run=True, label_grader="consistent with the reference")
    assert sum(r["original_label"] == "correct" for r in rows) == 14


def test_render_fills_item_and_sample():
    assert render("{{ item.q }} / {{sample.output_text}}", {"q": "hi"}, {"output_text": "yo"}) == "hi / yo"
    with pytest.raises(KeyError):
        render("{{ item.missing }}", {}, {})


@pytest.mark.parametrize("op,ref,expected", [
    ("eq", "Refund", 0.0), ("eq", "refund", 1.0), ("ne", "Refund", 1.0),
    ("like", "REF", 0.0), ("ilike", "REF", 1.0),
])
def test_string_check_matches_openai_case_rules(op, ref, expected):
    m = to_metric({"type": "string_check", "name": "s", "operation": op, "input": "{{ sample.output_text }}", "reference": ref}, track=False)
    assert scores(m, "refund")["s"] == expected


def test_text_similarity_adds_pass_score_from_threshold():
    c = {"type": "text_similarity", "name": "sim", "evaluation_metric": "rouge_l", "pass_threshold": 0.99,
         "input": "{{ sample.output_text }}", "reference": "{{ item.ref }}"}
    s = scores(to_metric(c, track=False), "a full refund in 30 days", ref="a full refund within 30 days")
    assert 0 < s["sim"] < 0.99 and s["sim (passed)"] == 0.0


def test_label_judge_uses_last_whole_word_label():
    assert parse_label("Not correct at all. Final: incorrect", ["correct", "incorrect"]) == "incorrect"
    assert parse_label("This is correct.", ["correct", "incorrect"]) == "correct"
    assert parse_label("no idea", ["correct", "incorrect"]) is None


def test_label_judge_scores_and_fills_templates():
    export = load_export(SAMPLE)
    judge = FakeJudge("The answer contradicts the reference.\nincorrect")
    m = to_metric(export.criterion("consistent with the reference"), judge=judge, track=False)
    item = export.items[1]["item"]
    s = m.score(output_text="Monthly plans get a prorated refund.", **item)
    assert s[0].value == 0.0 and s[0].metadata["label"] == "incorrect" and s[1].value == 0.0
    sent = judge.asked[0][-1]["content"]
    assert item["question"] in sent and "prorated refund" in sent and "correct, incorrect" in sent


def test_label_judge_with_no_label_fails_the_score_not_the_run():
    c = {"type": "label_model", "name": "j", "input": [{"role": "user", "content": "{{ sample.output_text }}"}],
         "labels": ["pass", "fail"], "passing_labels": ["pass"]}
    s = to_metric(c, judge=FakeJudge("hmm"), track=False).score(output_text="x")
    assert s[0].scoring_failed


SCORE_C = {"type": "score_model", "name": "q", "input": [{"role": "user", "content": "{{ sample.output_text }}"}],
           "range": [1, 5], "pass_threshold": 4}


def test_score_model_range_and_threshold():
    s = scores(to_metric(SCORE_C, judge=FakeJudge("Mostly right.\n3"), track=False), "x")
    assert s == {"q": 3.0, "q (passed)": 0.0}
    assert scores(to_metric(SCORE_C, judge=FakeJudge("Good.\n**4**\n"), track=False), "x")["q"] == 4.0


@pytest.mark.parametrize("reply", ["Mostly right. 3", "I'd give it 2/5", "Score: 2 of 5", "no number"])
def test_score_model_needs_a_number_alone_on_the_last_line(reply):
    s = to_metric(SCORE_C, judge=FakeJudge(reply), track=False).score(output_text="x")
    assert s[0].scoring_failed and len(s) == 1


def test_python_grader_runs_grade():
    src = "def grade(sample, item):\n    return float(len(sample['output_text']) <= item['limit'])\n"
    m = to_metric({"type": "python", "name": "short", "source": src}, allow_python=True, track=False)
    assert scores(m, "abc", limit=5)["short"] == 1.0


def _marker_grader(marker):
    return {"type": "python", "name": "py", "source": f"open({str(marker)!r}, 'w').write('ran')\n"
                                                      "def grade(sample, item):\n    return 1.0\n"}


def test_python_grader_from_an_export_needs_an_opt_in(tmp_path):
    marker = tmp_path / "ran.txt"
    multi = {"type": "multi", "name": "m", "calculate_output": "p", "graders": {"p": _marker_grader(marker)}}
    for c in (_marker_grader(marker), multi):
        with pytest.raises(PermissionError, match="allow-python-graders"):
            to_metric(c, track=False)
    assert not marker.exists()
    to_metric(multi, allow_python=True, track=False)
    assert marker.exists()


def test_baseline_stops_on_a_python_grader_before_touching_opik(tmp_path, monkeypatch):
    marker = tmp_path / "ran.txt"
    (tmp_path / "eval.json").write_text(json.dumps([_marker_grader(marker)]))
    (tmp_path / "items.jsonl").write_text(json.dumps({"id": "1", "item": {"question": "q"}}) + "\n")
    monkeypatch.setattr(baseline, "load_dataset", lambda *a: pytest.fail("wrote to Opik"))
    monkeypatch.setattr("sys.argv", ["baseline.py", str(tmp_path), "--model", "m", "--judge", "j"])
    with pytest.raises(SystemExit, match="allow-python-graders"):
        baseline.main()
    assert not marker.exists()


def test_multi_grader_formula():
    export = load_export(SAMPLE)
    m = to_metric(export.criterion("fact and wording"), track=False)
    item = export.items[0]["item"]
    s = m.score(output_text=item["reference_answer"], **item)[0]
    assert s.value == pytest.approx(1.0) and s.metadata["parts"]["fact"] == 1.0


def test_calculate_refuses_anything_but_arithmetic():
    assert calculate("min(a, b) * 2 + 1", {"a": 0.5, "b": 0.25}) == 1.5
    assert calculate("a + b ^ 2", {"a": 1, "b": 3}) == 10  # ^ is a power, with a power's precedence
    assert calculate("sqrt(a) + floor(b) + ceil(b) + log(exp(1))", {"a": 4, "b": 1.5}) == pytest.approx(6.0)
    assert calculate("log(a)", {"a": math.e}) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        calculate("__import__('os').system('true')", {})
    with pytest.raises(ValueError):
        calculate("c + 1", {"a": 1})
    for escape in ("a.__class__", "(lambda: 1)()", "'x' * 9", "[1] * 9", "max(*[1])", "open('f')"):
        with pytest.raises(ValueError):
            calculate(escape, {"a": 1})
    assert calculate("round(a, 2)", {"a": 0.123}) == 0.12


@pytest.mark.parametrize("formula", ["9 ** 9 ** 9", "9 ^ 9 ^ 9", "floor(1e300) ** floor(1e300)"])
def test_calculate_huge_power_fails_at_once(formula):
    # As integers these take minutes and gigabytes; as floats they overflow at once.
    with pytest.raises(OverflowError):
        calculate(formula, {})


def test_render_is_fast_on_many_unclosed_braces():
    import time
    started = time.time()
    assert render("{{" * 200_000, {}, {}) == "{{" * 200_000
    assert render("a {{ item.x }} b {{", {"x": "1"}, {}) == "a 1 b {{"
    assert time.time() - started < 1


def test_deeply_nested_json_answer_is_still_scored():
    m = to_metric({"type": "string_check", "name": "s", "operation": "ilike", "input": "{{ sample.output_text }}",
                   "reference": "["}, track=False)
    assert scores(m, "[" * 100_000)["s"] == 1.0


def test_agreement_counts_missing_as_disagreement():
    s = compare(["correct", "incorrect", "correct", "incorrect"], ["correct", "incorrect", None, "correct"])
    assert s["agree"] == 2 and s["missing"] == 1 and s["changes"] == {"correct -> (none)": 1, "incorrect -> correct": 1}


def test_every_listed_variant_builds():
    for grader, variant, *_ in PORTS:
        assert grader in {"string_check", "text_similarity", "label_model", "score_model", "python", "multi"}
    assert len(PORTS) == 19
    assert [p[3] for p in PORTS].count("no direct equivalent") == 4


def test_cosine_is_reported_as_not_ported():
    assert ("text_similarity", "cosine") in {(p[0], p[1]) for p in PORTS if p[2] == "not ported"}
    with pytest.raises(ValueError, match="embedding model"):
        to_metric({"type": "text_similarity", "name": "c", "evaluation_metric": "cosine",
                   "input": "{{ sample.output_text }}", "reference": "x"}, track=False)


def test_rouge_3_keeps_non_ascii_words_like_opik_rouge():
    c = {"type": "text_similarity", "name": "r", "evaluation_metric": "rouge_3",
         "input": "{{ sample.output_text }}", "reference": "{{ item.ref }}"}
    text = "Привет мир как дела"
    assert scores(to_metric(c, track=False), text, ref=text)["r"] == 1.0


def test_real_openai_output_items_load(tmp_path):
    """OpenAI's SDK: datasource_item_id is an int, and results carry passed and score, not label."""
    export = load_export(SAMPLE)
    items = [{"id": str(n), "item": row["item"]} for n, row in enumerate(export.items)]
    run = []
    for n, r in enumerate(export.run):
        results = [{k: v for k, v in res.items() if k != "label"} for res in r["results"]]
        run.append({**r, "datasource_item_id": n, "results": results})
    real = SavedExport(eval_def=export.eval_def, items=items, run=run)
    rows = dataset_items(real, with_original_run=True, label_grader="consistent with the reference")
    want = dataset_items(export, with_original_run=True, label_grader="consistent with the reference")
    assert len(rows) == 24 and [r["original_label"] for r in rows] == [r["original_label"] for r in want]


def test_items_without_a_saved_answer_or_label_are_left_out():
    export = load_export(SAMPLE)
    run = export.run[:20] + [{**export.run[20], "results": []}]
    rows = dataset_items(SavedExport(export.eval_def, export.items, run), with_original_run=True,
                         label_grader="consistent with the reference")
    assert len(rows) == 20


def test_fields_opik_reserves_are_kept_and_reach_the_grader():
    export = SavedExport({"testing_criteria": []}, [{"id": "a", "item": {"id": "X-1", "description": "d", "q": "hi"}}])
    row = dataset_items(export)[0]
    assert "id" not in row and "description" not in row and row["item__id"] == "X-1"
    m = to_metric({"type": "string_check", "name": "s", "operation": "eq", "input": "{{ item.id }} {{ item.description }}",
                   "reference": "X-1 d"}, track=False)
    # As Opik's evaluate() passes it: the stored fields plus Opik's own item id.
    assert scores(m, "x", id="opik-uuid", **row)["s"] == 1.0


def test_unsupported_template_is_an_error_not_text():
    with pytest.raises(ValueError, match="isn't supported"):
        render("{{ item.expected-answer }}", {"expected-answer": "x"}, {})
    m = to_metric({"type": "string_check", "name": "s", "operation": "ne", "input": "{{ sample.output_text }}",
                   "reference": "{{ item.expected-answer }}"}, track=False)
    assert m.score(output_text="x")[0].scoring_failed


def test_eval_json_can_be_just_the_criteria_list(tmp_path):
    shutil.copy(f"{SAMPLE}/items.jsonl", tmp_path / "items.jsonl")
    criteria = load_export(SAMPLE).criteria
    (tmp_path / "eval.json").write_text(json.dumps(criteria))
    assert load_export(tmp_path).criteria == criteria


class FakeDataset:
    def __init__(self, stored):
        self.stored, self.inserted = stored, []

    def get_items(self):
        return [dict(i, id="opik-uuid") for i in self.stored]

    def insert(self, items):
        self.inserted.extend(items)
        self.stored.extend(items)


class FakeClient:
    def __init__(self, dataset):
        self.dataset = dataset

    def get_or_create_dataset(self, name):
        return self.dataset


def test_load_dataset_refuses_different_rows_before_writing():
    items = [{"item_id": "a", "q": "1"}, {"item_id": "b", "q": "2"}]
    new = FakeDataset([])
    load_dataset(FakeClient(new), "d", items)
    assert new.inserted == items
    same = FakeDataset(list(items))
    load_dataset(FakeClient(same), "d", items)
    assert same.inserted == []
    other = FakeDataset([{"item_id": "a", "q": "changed"}, {"item_id": "b", "q": "2"}])
    with pytest.raises(ValueError, match="Nothing was changed"):
        load_dataset(FakeClient(other), "d", items)
    assert other.inserted == []


def test_baseline_mean_leaves_failed_scores_out_like_opik():
    s = baseline.summarize({"n": 4, "failed": 1, "sum": 3.0})
    assert s["mean"] == 1.0 and s["failed"] == 1
    assert baseline.summarize({"n": 2, "failed": 2, "sum": 0.0})["mean"] is None


def test_judge_calls_inside_multi_are_still_traced(monkeypatch):
    seen = []
    monkeypatch.setattr(graders.models_factory, "get", lambda model_name, track, **kw: seen.append(track) or FakeJudge())
    c = {"type": "multi", "name": "m", "calculate_output": "j", "graders": {"j": {
        "type": "label_model", "input": [{"role": "user", "content": "x"}], "labels": ["a", "b"], "passing_labels": ["a"]}}}
    m = to_metric(c, judge="ollama_chat/some-model")
    assert seen == [True] and m.graders["j"].track is False
