"""Shared extraction and exact numeric scoring for GSM8K completions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

_NUMBER = r"[+\-]?(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_SCALAR = re.compile(_NUMBER)
_FRACTION = re.compile(rf"({_NUMBER})\s*/\s*({_NUMBER})")
_LATEX_FRACTION = re.compile(rf"([+-]?)\\(?:d|t)?frac\s*\{{\s*({_NUMBER})\s*\}}\s*\{{\s*({_NUMBER})\s*\}}")
_BOX_START = re.compile(r"\\boxed\s*\{")
_BOX = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
_LABEL = re.compile(r"(?:####\s*|(?:the\s+)?(?:final\s+answer|answer)\b\s*(?:is\b|[:=])?\s*)(.*)", re.I)
_LABEL_IN_PROSE = re.compile(r"\b(?:the\s+)?(?:final\s+answer|answer)\b\s*(?:is\b|[:=])\s*", re.I)
_ALTERNATIVE = re.compile(r"\s+(?:or|and)\s+", re.I)
_ANSWER_TAG = re.compile(r"<answer\s*>(.*?)(</answer\s*>|(?=<answer\s*>|\Z))", re.I | re.S)
_REASONING_END = re.compile(r"</reasoning\s*>", re.I)
_STOP_TOKEN = re.compile(r"<\|(?:eot_id|endoftext)\|>")

ParseStatus = Literal["ok", "missing", "invalid", "conflict"]


@dataclass(frozen=True)
class ParsedAnswer:
    value: Fraction | None
    status: ParseStatus
    source: str | None = None


@dataclass(frozen=True)
class AnswerScore:
    reference: Fraction
    prediction: ParsedAnswer

    @property
    def correct(self) -> bool:
        return self.prediction.value == self.reference


def _unwrap(text: str) -> str:
    value = text.strip().strip("`").strip().rstrip(".!").strip().replace("−", "-")
    for left, right in (("$", "$"), (r"\(", r"\)"), (r"\[", r"\]"), ("**", "**")):
        if value.startswith(left) and value.endswith(right) and len(value) > len(left) + len(right):
            value = value[len(left) : -len(right)].strip()
    return value.removeprefix("$").lstrip()


def _number(text: str) -> Fraction | None:
    """Read a whole value, including slash and LaTeX fractions."""
    value = _unwrap(text)
    box = _BOX.fullmatch(value)
    if box is not None:
        value = _unwrap(box[1])

    try:
        if _SCALAR.fullmatch(value):
            return Fraction(value.replace(",", ""))
        slash = _FRACTION.fullmatch(value)
        if slash is not None:
            return Fraction(slash[1].replace(",", "")) / Fraction(slash[2].replace(",", ""))
        latex = _LATEX_FRACTION.fullmatch(value)
        if latex is not None:
            sign = -1 if latex[1] == "-" else 1
            return sign * Fraction(latex[2].replace(",", "")) / Fraction(latex[3].replace(",", ""))
    except (ValueError, ZeroDivisionError):
        return None
    return None


def _resolve(candidates: list[str], source: str) -> ParsedAnswer:
    values: set[Fraction] = set()
    for candidate in candidates:
        for part in _ALTERNATIVE.split(candidate):
            value = _number(part)
            if value is None:
                return ParsedAnswer(None, "invalid", source)
            values.add(value)
    if len(values) != 1:
        return ParsedAnswer(None, "conflict", source)
    return ParsedAnswer(values.pop(), "ok", source)


def _marked_candidates(text: str) -> tuple[list[str], str]:
    labels: list[str] = []
    bare_alternatives: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        markers = list(_LABEL_IN_PROSE.finditer(line))
        if markers:
            for index, marker in enumerate(markers):
                end = markers[index + 1].start() if index + 1 < len(markers) else len(line)
                labels.append(line[marker.end() : end])
        elif (label := _LABEL.fullmatch(line)) is not None:
            labels.append(label[1])
        elif _BOX.search(line):
            bare_alternatives.extend(
                part for part in _ALTERNATIVE.split(line) if not _BOX.search(part) and _number(part) is not None
            )
    boxes = [box[1] for box in _BOX.finditer(text)]
    if len(boxes) != len(_BOX_START.findall(text)):
        # Keep broken boxes visible to the resolver as invalid candidates.
        boxes.append("")
    return labels + boxes + bare_alternatives, "label" if labels else "boxed"


def parse_prediction(completion: str) -> ParsedAnswer:
    """Extract an explicit final answer before considering a last numeric line."""
    if not isinstance(completion, str):
        return ParsedAnswer(None, "invalid")
    text = _STOP_TOKEN.split(completion, maxsplit=1)[0]
    text = _REASONING_END.split(text)[-1].strip()
    if not text:
        return ParsedAnswer(None, "missing")

    tags = list(_ANSWER_TAG.finditer(text))
    if tags:
        candidates: list[str] = []
        for index, tag in enumerate(tags):
            inner = tag[1].strip()
            label = _LABEL.fullmatch(inner)
            candidates.append(label[1] if label else inner)
            next_tag_start = tags[index + 1].start() if index + 1 < len(tags) else len(text)
            outside, _ = _marked_candidates(text[tag.end() : next_tag_start])
            candidates.extend(outside)
        source = "answer_tag" if all(tag[2] for tag in tags) else "answer_tag_unclosed"
        return _resolve(candidates, source)

    candidates, source = _marked_candidates(text)
    if candidates:
        return _resolve(candidates, source)
    value = _number(text.splitlines()[-1])
    if value is not None:
        return ParsedAnswer(value, "ok", "last_line")
    return ParsedAnswer(None, "missing")


def score_answer(completion: str, reference: str) -> AnswerScore:
    """Compare a completion with a GSM8K reference or an already isolated answer."""
    candidate = reference.rsplit("####", 1)[-1] if isinstance(reference, str) else ""
    gold = _number(candidate)
    if gold is None:
        raise ValueError("No parseable numeric reference")
    return AnswerScore(gold, parse_prediction(completion))
