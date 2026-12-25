"""Inspect a screenshot with two locators, then measure defects in layout.py.

- macOS Vision finds text on any screen. Its boxes are used to check contrast.
- The 3B model finds text and buttons that collide, but only copes with simpler screens.
  Its boxes are used to check overlap. It is never asked to judge the layout: it gives the
  same answer for broken and clean screens.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from vlm_inspect.config import MAX_IMAGE_SIDE, MAX_TEXT_FOR_OVERLAP
from vlm_inspect.layout import (
    Element, find_low_contrast, find_overlaps, is_measurable, to_image_pixels,
)
from vlm_inspect.runner import LocalVLMRunner, Telemetry, load_image
from vlm_inspect.schema import Finding, Report, parse_elements
from vlm_inspect.vision_text import locate_text

PROMPT = """Detect every text, input box and button on this page. For a button, box the whole \
coloured button, not only its text. Output JSON only: \
[{"bbox_2d": [x1, y1, x2, y2], "type": "text|input|button", "label": "the visible text"}]"""


def _check_contrast(image: Image.Image) -> tuple[list[Finding], int]:
    text = [e for e in locate_text(image) if is_measurable(e)]
    if not text:
        raise ValueError("no text found")
    return find_low_contrast(image, text), len(text)


def _check_overlap(raw_text: str, size: tuple[int, int]) -> tuple[list[Finding], list[str]]:
    located, notes = parse_elements(raw_text)
    elements = [Element(e.label, to_image_pixels(e.bbox_2d, size)) for e in located]
    usable = [e for e in elements if is_measurable(e)]
    notes += [f"{e.label}: outside the image" for e in elements if e not in usable]
    if not usable:
        raise ValueError("no usable elements")
    return find_overlaps(usable), notes


def inspect_image(
    runner: LocalVLMRunner, image_path: str | Path, max_tokens: int = 1000
) -> tuple[Report, Telemetry | None]:
    """Return the report, and model telemetry if the model was needed."""
    path = Path(image_path)
    image = load_image(path, None)
    findings: list[Finding] = []
    not_checked: dict[str, str] = {}
    notes: list[str] = []
    text_count = 0
    raw_text = telemetry = None

    try:
        found, text_count = _check_contrast(image)
        findings += found
    except (RuntimeError, ValueError) as error:
        not_checked["contrast"] = str(error)

    if text_count > MAX_TEXT_FOR_OVERLAP:
        not_checked["overlap"] = f"screen too dense for the model ({text_count} text lines)"
    else:
        result = runner.run(
            PROMPT, path, max_tokens=max_tokens, max_image_side=MAX_IMAGE_SIDE
        )
        raw_text, telemetry = result.text, result.telemetry
        sent = image.copy()
        sent.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
        try:
            found, notes = _check_overlap(raw_text, sent.size)
            findings += found
        except ValueError as error:
            not_checked["overlap"] = str(error)

    if findings:
        status = "findings"
    elif len(not_checked) == 2:
        status = "abstained"
    else:
        status = "no_findings"
    report = Report(
        status=status, findings=findings, not_checked=not_checked,
        text_count=text_count, notes=notes, raw_text=raw_text,
    )
    return report, telemetry
