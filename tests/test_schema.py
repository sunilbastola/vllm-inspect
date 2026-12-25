import json

import pytest

from vlm_inspect.schema import parse_elements

SAVE = {"bbox_2d": [10, 10, 90, 30], "type": "button", "label": "Save"}


def test_valid_output_needs_no_repair():
    elements, repairs, dropped = parse_elements(json.dumps([SAVE]))
    assert elements[0].label == "Save"
    assert repairs == dropped == []


def test_code_fence_and_surrounding_text_are_repaired():
    elements, repairs, _ = parse_elements(f"```json\n{json.dumps([SAVE])}\n```")
    assert len(elements) == 1 and repairs == ["removed code fence"]
    elements, repairs, _ = parse_elements(f"Here: {json.dumps([SAVE])} Done.")
    assert len(elements) == 1 and repairs == ["ignored text around JSON"]


@pytest.mark.parametrize(
    "text",
    [
        "",
        "The layout looks fine.",
        json.dumps([SAVE, SAVE])[:-20],  # cut off by the token limit
        json.dumps(SAVE),
        "[]",
        json.dumps([{**SAVE, "label": "..."}]),
    ],
)
def test_unusable_output_raises(text):
    with pytest.raises(ValueError):
        parse_elements(text)


def test_bad_elements_are_dropped_without_losing_good_ones():
    elements, _, dropped = parse_elements(json.dumps([
        SAVE,
        {"bbox_2d": [1, 2, 3, 4]},
        {**SAVE, "bbox_2d": [90, 10, 10, 30]},
        {**SAVE, "bbox_2d": [1, 2, 3]},
        SAVE,
        "text",
    ]))
    assert len(elements) == 1
    assert dropped == [
        "element 2: invalid label",
        "element 3: invalid item",
        "element 4: invalid bbox_2d",
        "element 5: duplicate",
        "element 6: invalid item",
    ]
