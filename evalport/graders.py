"""Rebuild OpenAI Evals graders (testing_criteria) as Opik metrics.

    metric = to_metric(criterion, judge="ollama_chat/gemma3:4b")

Every metric takes the row's item fields plus `output_text` (what your task returns), fills the
grader's {{ item.* }} / {{ sample.* }} templates, and returns the grader's score. When the grader
had a pass rule (pass_threshold or passing_labels), it also returns "<name> (passed)" as 1 or 0,
because none of the Opik metrics used here takes a pass threshold.

PORTS lists every grader variant and how close the Opik version is.
"""

import ast
import json
import math
import operator
import re
import threading
from typing import Any, Callable, Optional

from opik.evaluation.metrics import (
    GLEU,
    METEOR,
    ROUGE,
    Contains,
    Equals,
    LevenshteinRatio,
    SentenceBLEU,
    base_metric,
    score_result,
)
from opik.evaluation.models import models_factory

from .export import render

# (grader, variant, Opik equivalent, how it ports, note). "one to one" = an Opik built-in computes the same check.
PORTS = [
    ("string_check", "eq", "Equals(case_sensitive=True)", "one to one", "Opik's Equals ignores case by default; OpenAI's eq doesn't"),
    ("string_check", "ne", "1 - Equals(case_sensitive=True)", "wrapper", "no 'not equal' metric; invert Equals"),
    ("string_check", "like", "Contains(case_sensitive=True)", "one to one", "Contains ignores case by default"),
    ("string_check", "ilike", "Contains()", "one to one", ""),
    ("text_similarity", "bleu", "SentenceBLEU", "one to one", "OpenAI doesn't publish its BLEU settings; Opik uses 4-grams, smoothing method1"),
    ("text_similarity", "gleu", "GLEU", "one to one", ""),
    ("text_similarity", "meteor", "METEOR", "one to one", "downloads NLTK wordnet on first use"),
    ("text_similarity", "rouge_1", "ROUGE(rouge_type='rouge1')", "one to one", "F-measure"),
    ("text_similarity", "rouge_2", "ROUGE(rouge_type='rouge2')", "one to one", "F-measure"),
    ("text_similarity", "rouge_l", "ROUGE(rouge_type='rougeL')", "one to one", "F-measure"),
    ("text_similarity", "rouge_3", "rouge_score library, rouge3", "wrapper", "Opik's ROUGE takes rouge1, rouge2, rougeL, rougeLsum only"),
    ("text_similarity", "rouge_4", "rouge_score library, rouge4", "wrapper", "same"),
    ("text_similarity", "rouge_5", "rouge_score library, rouge5", "wrapper", "same"),
    ("text_similarity", "fuzzy_match", "LevenshteinRatio (approximate)", "no direct equivalent", "OpenAI doesn't say which fuzzy ratio it used; scores can differ"),
    ("text_similarity", "cosine", "not ported", "no direct equivalent", "needs an embedding model; OpenAI doesn't say which one it used"),
    ("label_model", "-", "LabelJudge (this kit) on any LiteLLM model", "no direct equivalent", "a different judge model gives different labels: re-validate"),
    ("score_model", "-", "ScoreJudge (this kit) on any LiteLLM model", "no direct equivalent", "same; re-validate"),
    ("python", "-", "PythonGrader (this kit) runs grade(sample, item)", "wrapper", "runs in your process with your packages, not OpenAI's sandbox"),
    ("multi", "-", "MultiGrader (this kit) evaluates calculate_output", "wrapper", "Opik's AggregatedMetric needs the formula as a Python function"),
]
PASS_THRESHOLD_NOTE = "none of the Opik metrics used here takes a pass threshold; this kit adds a '<name> (passed)' score"

# Opik dataset items reserve these keys (crash or silently dropped), so a user field with one of
# these names is stored as "item__<name>" and renamed back before a grader sees it.
RESERVED_FIELDS = ("id", "trace_id", "span_id", "source", "description", "evaluators", "execution_policy")
RESERVED_PREFIX = "item__"


class PortedGrader(base_metric.BaseMetric):
    """Base: subclasses implement compute(item, sample) -> (value, reason, metadata)."""

    def __init__(self, criterion: dict, track: bool = True, project_name: Optional[str] = None):
        super().__init__(name=criterion.get("name") or criterion["type"], track=track, project_name=project_name)
        self.criterion = criterion

    def compute(self, item: dict, sample: dict) -> tuple[float, str, dict]:
        raise NotImplementedError

    def passed(self, value: float, metadata: dict) -> Optional[bool]:
        threshold = self.criterion.get("pass_threshold")
        return None if threshold is None else value >= float(threshold)

    def score(self, output_text: str, **item: Any) -> list[score_result.ScoreResult]:
        sample = _sample(output_text)
        for key in [k for k in item if k.startswith(RESERVED_PREFIX)]:
            item[key[len(RESERVED_PREFIX):]] = item.pop(key)
        try:
            value, reason, metadata = self.compute(item, sample)
        except Exception as e:  # one bad row shouldn't stop the run; it shows as a failed score
            return [score_result.ScoreResult(name=self.name, value=0.0, reason=f"{type(e).__name__}: {e}", scoring_failed=True)]
        results = [score_result.ScoreResult(name=self.name, value=value, reason=reason, metadata=metadata)]
        ok = self.passed(value, metadata)
        if ok is not None:
            results.append(score_result.ScoreResult(name=f"{self.name} (passed)", value=1.0 if ok else 0.0))
        return results


def _sample(output_text: str) -> dict:
    sample: dict[str, Any] = {"output_text": output_text}
    try:
        sample["output_json"] = json.loads(output_text)
    except (TypeError, ValueError, RecursionError):  # RecursionError: an answer like "[[[[..." nested too deep
        pass
    return sample


class StringCheck(PortedGrader):
    def __init__(self, criterion: dict, **kw: Any):
        super().__init__(criterion, **kw)
        op = criterion["operation"]
        if op not in ("eq", "ne", "neq", "like", "ilike"):
            raise ValueError(f"unknown string_check operation {op!r}")
        self.op = op
        # Built-ins with track=False: the outer metric is the one Opik records.
        self._equals = Equals(case_sensitive=True, track=False)
        self._contains = Contains(case_sensitive=(op == "like"), track=False)

    def compute(self, item: dict, sample: dict) -> tuple[float, str, dict]:
        text = render(self.criterion["input"], item, sample)
        ref = render(self.criterion["reference"], item, sample)
        if self.op == "eq":
            value = self._equals.score(output=text, reference=ref).value
        elif self.op in ("ne", "neq"):
            value = 1.0 - self._equals.score(output=text, reference=ref).value
        else:
            value = self._contains.score(output=text, reference=ref).value
        return float(value), f"{self.op} {ref!r}", {}

    def passed(self, value: float, metadata: dict) -> Optional[bool]:
        return value == 1.0


class TextSimilarity(PortedGrader):
    _BUILTIN: dict[str, Callable[[], Any]] = {
        "bleu": lambda: SentenceBLEU(track=False),
        "gleu": lambda: GLEU(track=False),
        "meteor": lambda: METEOR(track=False),
        "rouge_1": lambda: ROUGE(rouge_type="rouge1", track=False),
        "rouge_2": lambda: ROUGE(rouge_type="rouge2", track=False),
        "rouge_l": lambda: ROUGE(rouge_type="rougeL", track=False),
        "fuzzy_match": lambda: LevenshteinRatio(case_sensitive=True, track=False),
    }

    def __init__(self, criterion: dict, **kw: Any):
        super().__init__(criterion, **kw)
        metric = criterion["evaluation_metric"].replace("-", "_")
        self.metric_name = metric
        if metric in self._BUILTIN:
            self._metric = self._BUILTIN[metric]()
            self._rouge_n = None
        elif metric in ("rouge_3", "rouge_4", "rouge_5"):
            from opik.evaluation.metrics.heuristics.rouge import _UnicodeTokenizer
            from rouge_score import rouge_scorer

            self._metric = None
            key = "rouge" + metric[-1]
            # The tokenizer Opik's ROUGE uses (keeps letters of every script), so rouge_3 to 5 split text like rouge_1, 2 and l.
            self._rouge_n = (key, rouge_scorer.RougeScorer([key], tokenizer=_UnicodeTokenizer()))
        elif metric == "cosine":
            raise ValueError("text_similarity cosine isn't ported: it needs an embedding model, and OpenAI doesn't say "
                             "which one it used. Pick another metric or write your own embedding metric.")
        else:
            raise ValueError(f"unknown text_similarity metric {metric!r}")

    def compute(self, item: dict, sample: dict) -> tuple[float, str, dict]:
        text = render(self.criterion["input"], item, sample)
        ref = render(self.criterion["reference"], item, sample)
        if self._rouge_n:
            key, scorer = self._rouge_n
            value = scorer.score(ref, text)[key].fmeasure
        else:
            value = self._metric.score(output=text, reference=ref).value
        return float(value), self.metric_name, {}


_LABEL_INSTRUCTION = "\n\nAnswer with your reasoning, then end with exactly one of these labels on its own line: {labels}."
_SCORE_INSTRUCTION = "\n\nAnswer with your reasoning, then end with a single number from {low} to {high} on its own line."


class _ModelJudge(PortedGrader):
    def __init__(self, criterion: dict, judge: Any = None, temperature: Optional[float] = None, seed: Optional[int] = None,
                 timeout: Optional[float] = None, track_judge: bool = True, **kw: Any):
        # track_judge is separate from track: inside a multi grader the part isn't recorded as its own metric,
        # but its judge calls still are.
        super().__init__(criterion, **kw)
        if judge is None or isinstance(judge, str):
            model_kwargs: dict[str, Any] = {}
            if temperature is not None:
                model_kwargs["temperature"] = temperature
            if seed is not None:
                model_kwargs["seed"] = seed
            if timeout is not None:
                model_kwargs["timeout"] = timeout
            # judge=None falls back to Opik's default judge model; this kit always passes one.
            self._model = models_factory.get(model_name=judge, track=track_judge, **model_kwargs)
        else:
            self._model = judge  # anything with generate_chat_completion(messages=...), such as the tests' fake model
        self.judge_name = getattr(self._model, "model_name", repr(self._model))
        self.calls = 0
        self._lock = threading.Lock()

    def _ask(self, item: dict, sample: dict, instruction: str) -> str:
        messages = [{"role": m["role"] if m["role"] != "developer" else "system", "content": render(_content(m), item, sample)}
                    for m in self.criterion["input"]]
        messages[-1] = {**messages[-1], "content": messages[-1]["content"] + instruction}
        reply = self._model.generate_chat_completion(messages=messages)
        with self._lock:
            self.calls += 1
        return reply.get("content") or ""


def _content(message: dict) -> str:
    content = message.get("content", "")
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return content


def parse_label(text: str, labels: list[str]) -> Optional[str]:
    """The label that appears last in the reply, matched as a whole word ("incorrect" never counts as "correct")."""
    best, best_pos = None, -1
    for label in labels:
        for m in re.finditer(r"(?<![\w-])" + re.escape(label) + r"(?![\w-])", text, flags=re.IGNORECASE):
            if m.start() > best_pos:
                best, best_pos = label, m.start()
    return best


class LabelJudge(_ModelJudge):
    """label_model: the judge picks one of `labels`; the score is 1 if it's in `passing_labels`."""

    def compute(self, item: dict, sample: dict) -> tuple[float, str, dict]:
        labels = self.criterion["labels"]
        text = self._ask(item, sample, _LABEL_INSTRUCTION.format(labels=", ".join(labels)))
        label = parse_label(text, labels)
        if label is None:
            raise ValueError(f"no label in the judge's reply: {text[-300:]!r}")
        return (1.0 if label in self.criterion["passing_labels"] else 0.0), text[-1500:], {"label": label}

    def passed(self, value: float, metadata: dict) -> Optional[bool]:
        return value == 1.0


class ScoreJudge(_ModelJudge):
    """score_model: the judge gives a number in `range` (default 0 to 1), alone on the last line."""

    def compute(self, item: dict, sample: dict) -> tuple[float, str, dict]:
        low, high = self.criterion.get("range", [0, 1])
        text = self._ask(item, sample, _SCORE_INSTRUCTION.format(low=low, high=high))
        lines = [line.strip().strip("*`").strip() for line in text.strip().splitlines()]
        # Only a number alone on the last line counts: "2/5" or "score: 3" is a failed score, not a 5 or a 3.
        if not lines or not re.fullmatch(r"-?\d+(?:\.\d+)?", lines[-1]):
            raise ValueError(f"the judge's reply doesn't end with a number on its own line: {text[-300:]!r}")
        value = float(lines[-1])
        if not low <= value <= high:
            raise ValueError(f"judge gave {value}, outside {low} to {high}")
        return value, text[-1500:], {}


class PythonGrader(PortedGrader):
    """python: runs the grader's own grade(sample, item) in this process. Only use source you trust:
    to_metric builds one only with allow_python=True."""

    def __init__(self, criterion: dict, **kw: Any):
        super().__init__(criterion, **kw)
        namespace: dict[str, Any] = {}
        exec(compile(criterion["source"], f"<grader {self.name}>", "exec"), namespace)  # noqa: S102 (your own grader code)
        if "grade" not in namespace:
            raise ValueError(f"python grader {self.name!r} has no grade(sample, item) function")
        self._grade = namespace["grade"]

    def compute(self, item: dict, sample: dict) -> tuple[float, str, dict]:
        return float(self._grade(sample, item)), "grade(sample, item)", {}


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"min": min, "max": max, "abs": abs, "round": lambda x, n=0: round(x, int(n)), "floor": math.floor, "ceil": math.ceil,
          "exp": math.exp, "sqrt": math.sqrt, "log": math.log}


def calculate(formula: str, values: dict[str, float]) -> float:
    """Evaluate a multi grader's calculate_output: numbers, grader names, + - * / ^ (power, also **) and
    min, max, abs, floor, ceil, exp, sqrt, log (plus round). Nothing else runs."""
    formula = formula.replace("^", "**")  # OpenAI's ^ is a power; in Python it would be a bitwise xor

    def ev(node: ast.AST) -> float:
        # Every step is a float, so 9**9**9 overflows at once instead of building a huge integer for minutes.
        return float(_ev(node))

    def _ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in values:
                raise ValueError(f"calculate_output uses {node.id!r}, which isn't one of the graders {sorted(values)}")
            return values[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ValueError(f"calculate_output: {ast.dump(node)} isn't supported")
    return ev(ast.parse(formula, mode="eval"))


class MultiGrader(PortedGrader):
    def __init__(self, criterion: dict, judge: Any = None, judge_kw: Optional[dict] = None, allow_python: bool = False,
                 **kw: Any):
        super().__init__(criterion, **kw)
        # track=False: the parts aren't recorded as metrics of their own. Their judge calls are still traced (track_judge).
        self.graders = {key: to_metric({**g, "name": g.get("name") or key}, judge=judge, allow_python=allow_python,
                                       track=False, **(judge_kw or {}))
                        for key, g in criterion["graders"].items()}

    def compute(self, item: dict, sample: dict) -> tuple[float, str, dict]:
        values = {key: g.compute(item, sample)[0] for key, g in self.graders.items()}
        value = calculate(self.criterion["calculate_output"], values)
        return value, self.criterion["calculate_output"], {"parts": values}


_TYPES = {"string_check": StringCheck, "text_similarity": TextSimilarity, "label_model": LabelJudge,
          "score_model": ScoreJudge, "python": PythonGrader, "multi": MultiGrader}


def to_metric(criterion: dict, judge: Any = None, allow_python: bool = False, **kw: Any) -> PortedGrader:
    """One OpenAI grader -> one Opik metric. `judge` (a LiteLLM model name) is used by label_model and score_model.

    A python grader (or a multi grader holding one) is refused unless allow_python=True: building it runs its source."""
    kind = criterion.get("type")
    if kind not in _TYPES:
        raise ValueError(f"grader type {kind!r} isn't ported (endpoint graders and others call your own service: wrap that in a metric)")
    if kind == "python" and not allow_python:
        raise PermissionError(
            f"grader {criterion.get('name')!r} is a python grader: building it runs the code in its `source` on this machine, "
            "with your files, keys and network (OpenAI ran it in a sandbox). Read the source first; if you trust it, "
            "rerun with --allow-python-graders (in code: to_metric(..., allow_python=True)).")
    cls = _TYPES[kind]
    judge_kw = {k: kw.pop(k) for k in ("temperature", "seed", "timeout") if k in kw}
    if cls in (LabelJudge, ScoreJudge):
        return cls(criterion, judge=judge, **judge_kw, **kw)
    if cls is MultiGrader:
        return MultiGrader(criterion, judge=judge, judge_kw=judge_kw, allow_python=allow_python, **kw)
    return cls(criterion, **kw)
