# vlm-inspect

Inspects UI screenshots with a vision-language model running locally on Apple Silicon (MLX). Stages and progress are in README.md.

## Commands (run from the project root)
- Python: `src/vlm_inspect/.venv/bin/python` (the venv is inside the package folder, not at the root)
- Inspect images: `./vlm-inspect IMAGE... [--json]`; exit code 3 means some checks did not run
- Tests: `src/vlm_inspect/.venv/bin/python -m pytest`; they fake the model, so they are quick (about 25 s the first time, while macOS Vision starts up)
- Scripts need `PYTHONPATH=src`. Add `HF_HUB_OFFLINE=1` to use only cached weights.

## Conventions
- Defaults such as the model ID and image size live in `src/vlm_inspect/config.py`.
- Unit tests must not load the real model. Check model behaviour with a separate real run.
- Judge memory by `mlx_peak_mb`, not RSS, which misses most GPU memory.
- Never run two model benchmarks at once: they share the GPU and skew each other's timings.
- The model can misread small text confidently, so check its answers against the image before trusting a change.
- Vision (`vision_text.py`) locates text for contrast; the 3B model locates elements for overlap; `layout.py` judges. Do not ask the model whether a layout is broken: it answers the same for broken and clean screens.
- Do not use Vision boxes for overlap: it merges or trims colliding text.
- Repair only the formatting of model output (`schema.py`); never guess missing content.
- Never present `no_findings` as "the UI is fine", and always report `not_checked` with it.
- After changing the prompt, `layout.py`, `schema.py` or `vision_text.py`, run `detect.py` from the vlm-benchmark skill.

## Working with the user
- They are learning Claude Code through this project: say briefly which feature is in use and why.
