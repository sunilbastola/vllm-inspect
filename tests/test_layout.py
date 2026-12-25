import pytest
from PIL import Image, ImageDraw

from vlm_inspect.layout import Element, find_low_contrast, find_overlaps, to_image_pixels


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
    assert bool(find_overlaps([TEXT, Element("Other", box)])) == is_defect


@pytest.mark.parametrize(("ink", "is_defect"), [("black", False), ("#f0f0f0", True)])
def test_contrast(ink, is_defect):
    assert bool(find_low_contrast(screen(ink), [TEXT])) == is_defect


def test_box_is_scaled_from_model_grid_and_clipped():
    # A 1200x800 image is seen by the model as 1204x812.
    assert to_image_pixels([602, 406, 2000, 2000], (1200, 800)) == (600, 400, 1200, 800)
