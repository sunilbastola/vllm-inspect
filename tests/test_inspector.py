import json
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, ImageFont

from vlm_inspect import inspector
from vlm_inspect.layout import Element
from vlm_inspect.vision_text import locate_text

APART = [
    {"bbox_2d": [10, 10, 100, 30], "label": "Title"},
    {"bbox_2d": [10, 100, 100, 120], "label": "Save"},
]
COLLIDING = [APART[0], {"bbox_2d": [10, 20, 100, 40], "label": "Save"}]


@pytest.fixture
def screenshot(tmp_path):
    image = Image.new("RGB", (280, 280), "white")
    ImageDraw.Draw(image).text((12, 10), "Title", font=ImageFont.load_default(20), fill="black")
    ImageDraw.Draw(image).text((12, 60), "Faint", font=ImageFont.load_default(20), fill="#eee")
    path = tmp_path / "s.png"
    image.save(path)
    return path


@pytest.fixture
def inspect(monkeypatch, screenshot):
    """Inspect the screenshot with canned locators; also reports how often the model ran."""

    def run(text_elements, model_output):
        calls = []

        def fake_run(*args, **kwargs):
            calls.append(args)
            return SimpleNamespace(text=model_output, telemetry="telemetry")

        monkeypatch.setattr(inspector, "locate_text", lambda image: text_elements)
        report, telemetry = inspector.inspect_image(SimpleNamespace(run=fake_run), screenshot)
        return report, telemetry, len(calls)

    return run


TITLE = Element("Title", (10, 8, 70, 34))
FAINT = Element("Faint", (10, 58, 70, 84))


def test_clean_screen(inspect):
    report, telemetry, _ = inspect([TITLE], json.dumps(APART))
    assert report.status == "no_findings"
    assert report.not_checked == {}
    assert telemetry == "telemetry"


def test_each_locator_supplies_its_own_check(inspect):
    report, _, _ = inspect([TITLE, FAINT], json.dumps(COLLIDING))
    assert [(f.category, f.element) for f in report.findings] == [
        ("contrast", "Faint"),
        ("overlap", "Title / Save"),
    ]


def test_dense_screen_skips_model_but_still_checks_contrast(inspect):
    report, telemetry, model_calls = inspect([TITLE] * 40 + [FAINT], "unused")
    assert model_calls == 0 and telemetry is None
    assert report.status == "findings"
    assert "too dense" in report.not_checked["overlap"]


def test_bad_model_output_still_reports_contrast(inspect):
    report, _, _ = inspect([TITLE], '[{"bbox_2d": [1, 2')
    assert report.status == "no_findings"
    assert list(report.not_checked) == ["overlap"]
    assert report.raw_text == '[{"bbox_2d": [1, 2'


def test_boxes_outside_the_image_are_not_a_passed_check(inspect):
    report, _, _ = inspect([TITLE], json.dumps([{"bbox_2d": [900, 900, 950, 950], "label": "x"}]))
    assert list(report.not_checked) == ["overlap"]


def test_abstains_when_neither_check_ran(inspect):
    report, _, _ = inspect([], "no idea")
    assert report.status == "abstained"
    assert set(report.not_checked) == {"contrast", "overlap"}


def test_vision_box_is_in_image_pixels_from_the_top_left():
    # The real macOS recogniser, which needs no model download.
    image = Image.new("RGB", (600, 400), "white")
    ImageDraw.Draw(image).text((50, 40), "Settings", font=ImageFont.load_default(32), fill="black")
    [element] = locate_text(image)
    left, top, right, bottom = element.box
    assert element.label == "Settings"
    assert 40 <= left <= 55 and 35 <= top <= 55
    assert 150 <= right <= 200 and 65 <= bottom <= 90
