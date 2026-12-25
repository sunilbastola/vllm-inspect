import json

import pytest
from PIL import Image

from vlm_inspect import cli, inspector
from vlm_inspect.schema import Finding, Report

CLEAN = Report(status="no_findings")
FAINT = Report(
    status="findings",
    findings=[Finding(category="contrast", element="Title", description="Contrast is 1.2:1")],
)
PARTIAL = Report(status="no_findings", not_checked={"overlap": "screen too dense"})


@pytest.fixture
def run(monkeypatch, tmp_path):
    """Run the CLI on images named after the canned report each should get."""
    # setenv first, so the CLI's own change to the environment is undone after the test.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    reports = {"clean": CLEAN, "faint": FAINT, "partial": PARTIAL}

    def fake_inspect(runner, path):
        if path.stem == "crash":
            raise RuntimeError("boom")
        return reports[path.stem], None

    monkeypatch.setattr(inspector, "inspect_image", fake_inspect)
    for name in [*reports, "crash"]:
        Image.new("RGB", (10, 10)).save(tmp_path / f"{name}.png")
    (tmp_path / "text.png").write_text("not an image")
    return lambda *names, flags=(): cli.main([*flags, *(str(tmp_path / f"{n}.png") for n in names)])


@pytest.mark.parametrize(
    ("names", "code"),
    [
        (["clean"], 0),
        (["clean", "faint"], 1),
        (["clean", "partial"], 3),
        (["partial", "faint"], 1),
        (["faint", "missing"], 2),
        (["text"], 2),
        (["crash"], 2),
    ],
)
def test_exit_code(run, names, code):
    assert run(*names) == code


def test_unchecked_is_shown_and_not_called_clean(run, capsys):
    run("partial")
    out = capsys.readouterr().out
    assert "No contrast problems found" in out
    assert "NOT CHECKED, overlap: screen too dense" in out


@pytest.mark.parametrize("bad", ["missing", "text", "crash"])
def test_bad_image_does_not_stop_the_rest(run, capsys, bad):
    run(bad, "faint")
    captured = capsys.readouterr()
    assert f"{bad}.png" in captured.err
    assert "contrast: Title" in captured.out


def test_json_output_is_valid_and_includes_errors(run, capsys):
    run("faint", "missing", flags=["--json"])
    first, second = json.loads(capsys.readouterr().out)
    assert first["report"]["findings"][0]["element"] == "Title"
    assert second["error"] == "file not found"
