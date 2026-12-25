from types import SimpleNamespace

import pytest
from PIL import Image

from vlm_inspect import runner as runner_module
from vlm_inspect.runner import LocalVLMRunner, _load_image


@pytest.fixture
def screenshot(tmp_path):
    path = tmp_path / "shot.png"
    Image.new("RGBA", (3000, 2000)).save(path)
    return path


@pytest.fixture
def fake_runner(monkeypatch):
    """A runner whose model is replaced by a canned stream; records what it was sent."""
    sent = {}

    def fake_stream(model, processor, prompt, **kwargs):
        sent.update(kwargs)
        yield SimpleNamespace(text="Hel", prompt_tokens=7, generation_tokens=1, generation_tps=50.0)
        # An empty chunk still counts as a generated token.
        yield SimpleNamespace(text="", prompt_tokens=7, generation_tokens=2, generation_tps=50.0)
        yield SimpleNamespace(text="lo", prompt_tokens=7, generation_tokens=3, generation_tps=40.0)

    monkeypatch.setattr(runner_module, "stream_generate", fake_stream)
    monkeypatch.setattr(runner_module, "apply_chat_template", lambda *a, **k: "prompt")
    runner = LocalVLMRunner()
    runner.model = runner.processor = runner.config = object()
    return runner, sent


def test_large_image_is_shrunk_and_keeps_aspect_ratio(screenshot):
    assert _load_image(screenshot, 1500).size == (1500, 1000)


def test_small_image_is_not_enlarged(screenshot):
    assert _load_image(screenshot, 9000).size == (3000, 2000)


def test_no_limit_keeps_original_size(screenshot):
    assert _load_image(screenshot, None).size == (3000, 2000)


def test_run_reports_model_token_counts(fake_runner, screenshot):
    runner, sent = fake_runner
    result = runner.run("hi", image_path=screenshot, max_image_side=1500)

    assert result.text == "Hello"
    assert result.telemetry.prompt_tokens == 7
    assert result.telemetry.output_tokens == 3
    assert result.telemetry.tokens_per_sec == 40.0
    assert result.telemetry.image_size == (1500, 1000)
    assert sent["image"][0].size == (1500, 1000)


def test_run_without_image(fake_runner):
    runner, sent = fake_runner
    assert runner.run("hi").telemetry.image_size is None
    assert sent["image"] is None


def test_missing_image_raises(fake_runner):
    runner, _ = fake_runner
    with pytest.raises(FileNotFoundError):
        runner.run("hi", image_path="nope.png")
