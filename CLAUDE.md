# vlm-inspect

Inspects UI screenshots with a vision-language model running locally on Apple Silicon (MLX). Stages and progress are in README.md.

## Commands (run from the project root)
- Python: `src/vlm_inspect/.venv/bin/python` (the venv is inside the package folder, not at the root)
- Tests: `src/vlm_inspect/.venv/bin/python -m pytest`; they fake the model, so they are quick
- Scripts need `PYTHONPATH=src`. Add `HF_HUB_OFFLINE=1` to use only cached weights.

## Conventions
- Defaults such as the model ID and image size live in `src/vlm_inspect/config.py`.
- Unit tests must not load the real model. Check model behaviour with a separate real run.
- Judge memory by `mlx_peak_mb`, not RSS, which misses most GPU memory.
- Never run two model benchmarks at once: they share the GPU and skew each other's timings.
- The model can misread small text confidently, so check its answers against the image before trusting a change.

## Working with the user
- They are learning Claude Code through this project: say briefly which feature is in use and why.
