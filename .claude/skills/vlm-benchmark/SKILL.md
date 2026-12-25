---
name: vlm-benchmark
description: Benchmarks the local vision-language model on speed, memory and reading accuracy across image sizes. Use when asked to benchmark or time the model, compare image sizes or models, check whether a change to the prompt, model or code made it slower, less accurate or worse at finding layout defects, or add a screenshot to the benchmark.
---

# VLM benchmark

Two scripts. Use the one that fits the question:
- `benchmark.py` (below): speed, memory and how well the model reads text at each image size.
- `detect.py`: how many planted layout defects the inspector finds. Run it after changing the prompt, `layout.py`, `schema.py` or the model:

```bash
src/vlm_inspect/.venv/bin/python .claude/skills/vlm-benchmark/scripts/detect.py
```

`detect.py` tests the screens in `benchmarks/layout/`, with the expected defects in `cases.json`. Report the caught, missed and extra counts per defect type. Do not tune on these screens until they all pass; that only fits the test. Add new screens instead.

## Reading and speed

Run from the project root. Run the script; there is no need to read it first.

```bash
src/vlm_inspect/.venv/bin/python .claude/skills/vlm-benchmark/scripts/benchmark.py
```

It takes about a minute, prints a table, and saves full results to `benchmarks/results/`.

Options:
- `--sizes 1512 1024`: longest image sides to test, in pixels
- `--case benchmarks/cases/NAME.json`: a different screenshot and question set
- `--model ID`: a different MLX model. It must already be downloaded; if it is not, ask the user before downloading.
- `--repeats N`: timed runs per size (default 2)

## Steps
1. Run one benchmark at a time, with no other model running. They share the GPU and distort each other's timings.
2. If the two times for a size differ by more than about 15%, say so and rerun before drawing a conclusion.
3. To judge a change, compare with an earlier file in `benchmarks/results/` that has the same case, model and sizes.
4. Report the table, then the smallest size that still gets every answer right.
5. For any wrong answer, quote what the model said next to what was expected.
6. State the limits: how many screenshots were tested, and that this measures reading, not the quality of UI critique.

Do not change `MAX_IMAGE_SIDE` or the README from one result. Recommend the change and let the user decide.

To add a screenshot or question, read [references/adding-cases.md](references/adding-cases.md).
