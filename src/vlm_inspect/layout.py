"""Measure layout defects from element boxes found elsewhere."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

from PIL import Image

from vlm_inspect.schema import Finding

# Qwen2.5-VL rounds image sides to a multiple of this and answers in that pixel space.
GRID = 28
MIN_OVERLAP = 0.15  # below this, boxes merely touch because of small location errors
CONTAINED = 0.85  # above this, one box is inside the other, like text in a button
MIN_CONTRAST = 3.0  # WCAG minimum for large text


@dataclass(frozen=True)
class Element:
    label: str
    box: tuple[float, float, float, float]  # left, top, right, bottom in image pixels


def to_image_pixels(box: list[float], size: tuple[int, int]) -> tuple[float, float, float, float]:
    """Convert a model box to pixels of the image that was sent, clipped to its edges."""
    sx, sy = (side / (round(side / GRID) * GRID) for side in size)
    x1, y1, x2, y2 = box
    return (
        max(0, x1 * sx), max(0, y1 * sy),
        min(size[0], x2 * sx), min(size[1], y2 * sy),
    )


def _overlap(a: Element, b: Element) -> float:
    """Shared area as a fraction of the smaller box."""
    (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = a.box, b.box
    width, height = min(ax2, bx2) - max(ax1, bx1), min(ay2, by2) - max(ay1, by1)
    if width <= 0 or height <= 0:
        return 0.0
    return width * height / min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))


def _luminance(rgb: tuple[int, int, int]) -> float:
    channels = [c / 255 for c in rgb]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(image: Image.Image, element: Element) -> float:
    """WCAG contrast between the most common colour in the box and the strongest other one."""
    crop = image.crop(tuple(round(v) for v in element.box))
    counts = Counter(crop.get_flattened_data())
    total = sum(counts.values())
    background = _luminance(counts.most_common(1)[0][0])
    best, seen = 1.0, 0
    ratios = []
    for colour, count in counts.items():
        value = _luminance(colour)
        ratios.append(((max(value, background) + 0.05) / (min(value, background) + 0.05), count))
    # Skip the strongest 1% of pixels so a stray line at the edge does not hide faint text.
    for ratio, count in sorted(ratios, reverse=True):
        seen += count
        if seen >= total * 0.01:
            best = ratio
            break
    return best


def is_measurable(element: Element) -> bool:
    left, top, right, bottom = element.box
    return right - left >= 2 and bottom - top >= 2


def find_overlaps(elements: list[Element]) -> list[Finding]:
    findings = []
    for a, b in combinations(elements, 2):
        share = _overlap(a, b)
        if MIN_OVERLAP < share < CONTAINED:
            findings.append(Finding(
                category="overlap",
                element=f"{a.label} / {b.label}",
                description=f"Boxes share {share:.0%} of the smaller element",
            ))
    return findings


def find_low_contrast(image: Image.Image, elements: list[Element]) -> list[Finding]:
    findings = []
    for element in elements:
        ratio = contrast(image, element)
        if ratio < MIN_CONTRAST:
            findings.append(Finding(
                category="contrast",
                element=element.label,
                description=f"Contrast is {ratio:.1f}:1, below {MIN_CONTRAST}:1",
            ))
    return findings
