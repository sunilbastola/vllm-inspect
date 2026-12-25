"""Validate what the model located, and define the report the inspector returns."""

from __future__ import annotations

import json
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel, ConfigDict, FiniteFloat, StringConstraints, ValidationError, model_validator,
)

# Must contain a letter or digit, so placeholders such as "..." are rejected.
Text = Annotated[str, StringConstraints(strip_whitespace=True, max_length=300, pattern=r"\w")]


class LocatedElement(BaseModel):
    model_config = ConfigDict(frozen=True)

    bbox_2d: tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]
    label: Text

    @model_validator(mode="after")
    def _box_has_area(self) -> LocatedElement:
        x1, y1, x2, y2 = self.bbox_2d
        if x2 <= x1 or y2 <= y1:
            raise ValueError("box has no area")
        return self


class Finding(BaseModel):
    category: Literal["overlap", "contrast"]
    element: str
    description: str


class Report(BaseModel):
    # findings:    at least one measured defect
    # no_findings: nothing measured by the checks that ran; always read not_checked as well
    # abstained:   neither check could run
    status: Literal["findings", "no_findings", "abstained"]
    findings: list[Finding] = []
    not_checked: dict[Literal["contrast", "overlap"], str] = {}  # check -> why it did not run
    text_count: int = 0  # lines of text found by macOS Vision
    notes: list[str] = []  # repairs to the model output and elements that were rejected
    raw_text: str | None = None  # None when the model was not used


def _extract(text: str) -> tuple[list[Any], list[str]]:
    repairs = []
    text = text.strip()
    if fence := re.search(r"```(?:json)?\s*(.*?)(?:```|$)", text, re.DOTALL):
        text = fence[1].strip()
        repairs.append("removed code fence")
    start = re.search(r"[\[{]", text)
    if start is None:
        raise ValueError("no JSON in output")
    try:
        data, end = json.JSONDecoder().raw_decode(text, start.start())
    except json.JSONDecodeError as error:
        # Cut-off output lands here. Guessing the missing part would invent content.
        raise ValueError(f"invalid JSON: {error.msg}") from error
    if text[: start.start()].strip() or text[end:].strip():
        repairs.append("ignored text around JSON")
    if not isinstance(data, list):
        raise ValueError("JSON is not a list of elements")
    return data, repairs


def parse_elements(text: str) -> tuple[list[LocatedElement], list[str]]:
    """Return the elements, plus notes on repairs and rejects. Raises ValueError if unusable."""
    items, notes = _extract(text)
    elements: list[LocatedElement] = []
    for number, item in enumerate(items, 1):
        try:
            element = LocatedElement.model_validate(item)
        except ValidationError as error:
            fields = sorted({str(e["loc"][0]) if e["loc"] else "item" for e in error.errors()})
            notes.append(f"element {number}: invalid {', '.join(fields)}")
            continue
        if element in elements:
            notes.append(f"element {number}: duplicate")
        else:
            elements.append(element)
    if not elements:
        raise ValueError("no usable elements")
    return elements, notes
