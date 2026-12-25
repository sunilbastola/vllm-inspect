import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / ".claude/skills/vlm-benchmark/scripts/benchmark.py"
spec = importlib.util.spec_from_file_location("benchmark", SCRIPT)
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)

QUESTIONS = [{"ask": "File?", "expect": "config.py"}, {"ask": "Version?", "expect": "0.168.0"}]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1) config.py\n2) fastapi-0.168.0", [True, True]),
        ("1. The file is Config.py.\n2. 0.168.0", [True, True]),
        ("1) config.py\n2) 10.168.0", [True, False]),
        ("1) 0.168.0\n2) config.py", [False, False]),  # right values, wrong questions
        ("2) 0.168.0", [False, True]),
        ("I cannot tell.", [False, False]),
    ],
)
def test_grade(text, expected):
    assert [r["correct"] for r in benchmark.grade(text, QUESTIONS)] == expected
