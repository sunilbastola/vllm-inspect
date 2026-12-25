"""Inspect a screenshot: the model locates elements, then layout.py measures defects.

Asking the 3B model to judge a layout does not work: it gives the same answer for broken and
clean screens. It locates text accurately, so that is all it is asked to do.
"""

from __future__ import annotations

from pathlib import Path

from vlm_inspect.config import MAX_IMAGE_SIDE
from vlm_inspect.layout import Element, find_defects, to_image_pixels
from vlm_inspect.runner import LocalVLMRunner, Telemetry, load_image
from vlm_inspect.schema import Report, parse_elements

PROMPT = """Detect every text, input box and button on this page. For a button, box the whole \
coloured button, not only its text. Output JSON only: \
[{"bbox_2d": [x1, y1, x2, y2], "type": "text|input|button", "label": "the visible text"}]"""


def inspect_image(
    runner: LocalVLMRunner, image_path: str | Path, max_tokens: int = 1000
) -> tuple[Report, Telemetry]:
    result = runner.run(
        PROMPT, image_path, max_tokens=max_tokens, max_image_side=MAX_IMAGE_SIDE
    )
    try:
        located, repairs, dropped = parse_elements(result.text)
    except ValueError as error:
        report = Report(status="abstained", reason=str(error), raw_text=result.text)
        return report, result.telemetry

    # Measure on the same pixels the model saw.
    image = load_image(Path(image_path), MAX_IMAGE_SIDE)
    elements = []
    for item in located:
        element = Element(item.label, to_image_pixels(item.bbox_2d, image.size))
        left, top, right, bottom = element.box
        if right - left < 2 or bottom - top < 2:
            dropped.append(f"{item.label}: outside the image")
        else:
            elements.append(element)

    if not elements:
        report = Report(
            status="abstained", reason="no usable elements", repairs=repairs,
            dropped=dropped, raw_text=result.text,
        )
        return report, result.telemetry
    findings = find_defects(image, elements)
    report = Report(
        status="findings" if findings else "no_findings",
        findings=findings,
        element_count=len(elements),
        repairs=repairs,
        dropped=dropped,
        raw_text=result.text,
    )
    return report, result.telemetry
