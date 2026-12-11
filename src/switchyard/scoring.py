"""Turn a model's answer into a score between 0 and 1.

Scores are strict on purpose. If an answer names two labels, or none, it is
wrong; picking one for the model would make weak models look better.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from switchyard.data.schema import Manifest, Scalar

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Score:
    value: float
    correct: bool
    parsed: str | None = None
    note: str | None = None


def _clean(text: str) -> str:
    return " ".join(text.strip().strip("`'\"").split()).casefold()


def extract_label(output: str, labels: tuple[str, ...]) -> str | None:
    """The single label the output names, or None if it names zero or several."""
    text = _clean(output)
    text = re.sub(r"^(label|intent|answer)\s*[:\-]\s*", "", text)
    text = text.rstrip(".").strip("`'\"")
    by_lower = {label.casefold(): label for label in labels}
    if text in by_lower:
        return by_lower[text]
    found = {
        label
        for low, label in by_lower.items()
        if re.search(rf"(?<![\w]){re.escape(low)}(?![\w])", text)
    }
    return found.pop() if len(found) == 1 else None


def score_label(output: str, gold: str, labels: tuple[str, ...]) -> Score:
    predicted = extract_label(output, labels)
    if predicted is None:
        return Score(0.0, False, None, "no single valid label")
    ok = predicted == gold
    return Score(1.0 if ok else 0.0, ok, predicted)


def score_exact(output: str, gold: str) -> Score:
    ok = _clean(output) == _clean(gold)
    return Score(1.0 if ok else 0.0, ok, output.strip())


def parse_json_object(output: str) -> dict[str, object] | None:
    """Parse a JSON object from the output, allowing a ```json fence or stray prose."""
    decoder = json.JSONDecoder()
    candidates = [m.group(1) for m in _FENCE.finditer(output)] + [output]
    for text in candidates:
        # Try each "{" in turn: the first one that decodes to an object wins.
        start = text.find("{")
        while start != -1:
            try:
                value, _ = decoder.raw_decode(text, start)
            except json.JSONDecodeError:
                value = None
            if isinstance(value, dict):
                return value
            start = text.find("{", start + 1)
    return None


def _same(a: object, b: Scalar) -> bool:
    if isinstance(a, str) and isinstance(b, str):
        return _clean(a) == _clean(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if isinstance(a, int | float) and isinstance(b, int | float):
        return float(a) == float(b)
    return a == b


def score_json_fields(output: str, gold: dict[str, Scalar]) -> Score:
    """Field-level F1. Correct only when every field matches and nothing extra appears."""
    predicted = parse_json_object(output)
    if predicted is None:
        return Score(0.0, False, None, "no JSON object")
    matched = sum(1 for k, v in gold.items() if k in predicted and _same(predicted[k], v))
    precision = matched / len(predicted) if predicted else 0.0
    recall = matched / len(gold) if gold else 1.0
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    if not gold and not predicted:
        f1 = 1.0
    ok = matched == len(gold) and len(predicted) == len(gold)
    return Score(f1, ok, json.dumps(predicted, sort_keys=True, ensure_ascii=False))


def score(
    manifest: Manifest, output: str, gold: str | dict[str, Scalar], finish_reason: str
) -> Score:
    """Score one answer for the dataset's task. A truncated answer is always wrong."""
    if finish_reason != "stop":
        return Score(0.0, False, None, "truncated")
    if manifest.task == "classification":
        assert isinstance(gold, str) and manifest.labels
        return score_label(output, gold, manifest.labels)
    if manifest.task == "extraction":
        assert isinstance(gold, dict)
        return score_json_fields(output, gold)
    # Open-ended generation needs a calibrated judge (phase 2); exact match until then.
    assert isinstance(gold, str)
    return score_exact(output, gold)
