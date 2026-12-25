"""Benchmark the local VLM across image sizes. See ../SKILL.md for usage."""

import argparse
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download a model by surprise
sys.path.insert(0, str(ROOT / "src"))


def grade(text: str, questions: list[dict]) -> list[dict]:
    """Match each numbered answer line to its question and check the expected value."""
    answers = {}
    for line in text.splitlines():
        if m := re.match(r"\s*(\d+)\s*[.):]\s*(.*)", line):
            answers.setdefault(int(m[1]), m[2].strip())
    results = []
    for number, q in enumerate(questions, 1):
        answer = answers.get(number, "")
        # Whole-value match, so 0.168.0 is not found inside 10.168.0.
        pattern = rf"(?<![\w.]){re.escape(q['expect'])}(?!\w)"
        correct = re.search(pattern, answer, re.IGNORECASE) is not None
        results.append({**q, "answer": answer, "correct": correct})
    return results


def main() -> None:
    from vlm_inspect.config import MODEL_ID
    from vlm_inspect.runner import LocalVLMRunner

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, default=ROOT / "benchmarks/cases/sample_ui.json")
    parser.add_argument("--sizes", type=int, nargs="+", default=[3024, 2016, 1512, 1024, 768])
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sizes) < 1:
        parser.error("--repeats and --sizes must be positive")

    case = json.loads(args.case.read_text())
    questions = case["questions"]
    image = ROOT / case["image"]
    prompt = "Answer briefly, one numbered line per question:\n" + "\n".join(
        f"{i}) {q['ask']}" for i, q in enumerate(questions, 1)
    )

    runner = LocalVLMRunner(args.model)

    def run(size: int):
        return runner.run(prompt, image, max_tokens=40 * len(questions), max_image_side=size)

    run(512)  # warm-up: the first run is slower and would skew the results

    rows = []
    print(f"model: {args.model}\ncase:  {args.case.stem}\n")
    print("| Image | Prompt tokens | First token (s) | Tokens/s | Peak MLX (GiB) | Correct |")
    print("|---|---|---|---|---|---|")
    for size in args.sizes:
        runs = [run(size) for _ in range(args.repeats)]
        t = runs[0].telemetry
        graded = [grade(r.text, questions) for r in runs]
        # Report the worst run, so an answer that is only sometimes right is not hidden.
        worst = min(graded, key=lambda g: sum(x["correct"] for x in g))
        rows.append({
            "max_side": size,
            "answers": worst,
            "runs": [r.to_dict() for r in runs],
        })
        print(
            f"| {t.image_size[0]}x{t.image_size[1]} | {t.prompt_tokens} "
            f"| {' / '.join(f'{r.telemetry.ttft_s:.2f}' for r in runs)} "
            f"| {min(r.telemetry.tokens_per_sec for r in runs):.0f} "
            f"| {max(r.telemetry.mlx_peak_mb for r in runs) / 1024:.2f} "
            f"| {sum(x['correct'] for x in worst)}/{len(questions)} |",
            flush=True,
        )

    wrong = [(r["max_side"], a) for r in rows for a in r["answers"] if not a["correct"]]
    if wrong:
        print("\nWrong answers:")
        for size, a in wrong:
            print(f"- {size}px: {a['ask']} expected {a['expect']!r}, got {a['answer']!r}")

    now = datetime.now()
    out = ROOT / "benchmarks/results" / f"{now:%Y%m%d-%H%M%S}-{args.case.stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "created": now.isoformat(timespec="seconds"),
        "model": args.model,
        "case": args.case.stem,
        "results": rows,
    }, indent=2) + "\n")
    print(f"\nSaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
