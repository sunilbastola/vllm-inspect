import json
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from vlm_inspect.inspector import inspect_image
from vlm_inspect.layout import Element, find_defects, to_image_pixels


def screen(ink="black"):
    image = Image.new("RGB", (280, 280), "white")
    draw = ImageDraw.Draw(image)
    for x in range(12, 90, 6):
        draw.line((x, 14, x, 26), fill=ink, width=2)
    return image


TEXT = Element("Title", (10, 10, 100, 30))


@pytest.mark.parametrize(
    ("box", "is_defect"),
    [
        ((10, 20, 100, 40), True),  # half covered
        ((10, 29, 100, 49), False),  # touching, within location error
        ((0, 0, 200, 60), False),  # text inside its button
        ((150, 10, 250, 30), False),  # apart
    ],
)
def test_overlap(box, is_defect):
    image = screen()
    ImageDraw.Draw(image).point((box[0] + 1, box[1] + 1), fill="black")
    findings = find_defects(image, [TEXT, Element("Other", box)])
    assert any(f.category == "overlap" for f in findings) == is_defect


@pytest.mark.parametrize(("ink", "is_defect"), [("black", False), ("#f0f0f0", True)])
def test_contrast(ink, is_defect):
    assert bool(find_defects(screen(ink), [TEXT])) == is_defect


def test_box_is_scaled_from_model_grid_and_clipped():
    # A 1200x800 image is seen by the model as 1204x812.
    assert to_image_pixels([602, 406, 2000, 2000], (1200, 800)) == (600, 400, 1200, 800)


@pytest.mark.parametrize(
    ("text", "status"),
    [
        (json.dumps([{"bbox_2d": [10, 10, 100, 30], "label": "Title"}]), "no_findings"),
        (json.dumps([{"bbox_2d": [900, 900, 950, 950], "label": "Title"}]), "abstained"),
        ("no idea", "abstained"),
    ],
)
def test_inspect_status(tmp_path, text, status):
    path = tmp_path / "s.png"
    screen().save(path)
    runner = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(text=text, telemetry=None))
    report, _ = inspect_image(runner, path)
    assert report.status == status
    assert report.raw_text == text


def test_inspect_reports_measured_defect(tmp_path):
    path = tmp_path / "s.png"
    screen("#f0f0f0").save(path)
    text = json.dumps([{"bbox_2d": [10, 10, 100, 30], "label": "Title"}])
    runner = SimpleNamespace(run=lambda *a, **k: SimpleNamespace(text=text, telemetry=None))
    report, _ = inspect_image(runner, path)
    assert report.status == "findings"
    assert report.findings[0].category == "contrast"
