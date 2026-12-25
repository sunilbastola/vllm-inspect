# Local Multimodal UI & Diff Inspector (`m5-vlm-inspect`)

A local-first vision-language inspection prototype built on **Apple Silicon (M5 Pro, 24 GB unified memory, 1 TB storage)** using `mlx-vlm` and Python. Designed to inspect UI screenshots and code/diff context locally while measuring real runtime behavior (`load_time_s`, `TTFT`, generation speed, and process RSS memory) instead of relying on unmeasured model calls.

## Hardware & Environment Profile

- **Machine:** Apple M5 Pro, 24 GB Unified Memory, 1 TB Storage
- **Runtime:** Python (`arm64` virtual environment), `mlx-vlm`, `psutil`, `pydantic`, `fastapi`, `pytest`, `pillow`
- **Baseline Model:** `mlx-community/Qwen2.5-VL-3B-Instruct-4bit` (cached locally after initial Hugging Face Hub download)

---

## Stage-by-Stage Progress

### Stage 1: Environment Setup & Baseline VLM Check — `[x] Completed`
- Created project directories and isolated `.venv` on native `arm64` Python.
- Installed `mlx-vlm` and supporting packages (`fastapi`, `uvicorn`, `pydantic`, `psutil`, `pytest`, `pillow`).
- Ran baseline multimodal inference on a sample screenshot (`sample_ui.png`) to confirm local execution and cache weights locally.

### Stage 2: Telemetry & `LocalVLMRunner` (`runner.py`) — `[x] Completed`
- Implemented `LocalVLMRunner` in `src/vlm_inspect/runner.py` using `stream_generate` to track:
  - Model load time (`load_time_s`) and RSS memory delta across model loading
  - Time-to-First-Token (`ttft_s`), total time, decode time, and output token rate (`tokens_per_sec`)
  - Process RSS memory before and after inference (`rss_before_mb`, `rss_after_run_mb`, `rss_delta_mb`), plus peak MLX memory (`mlx_peak_mb`), which is the reliable figure for GPU use

### Stage 3: Structured Output, Repair & Fallback (`schema.py`, `layout.py`, `vision_text.py`, `inspector.py`) — `[x] Completed`
Two locators find elements, and `layout.py` measures defects from their boxes:

| Check | Locator | Works on |
|---|---|---|
| Contrast | macOS Vision text recognition | Any screen, including dense ones |
| Overlap | Qwen2.5-VL-3B | Screens with up to 40 lines of text (`MAX_TEXT_FOR_OVERLAP`) |

- The model is never asked to judge a layout. Seven prompts asking it to describe or judge gave no usable difference between a broken screen and its clean twin.
- `inspect_image()` returns `findings`, `no_findings` or `abstained`. `not_checked` lists any check that could not run and why, so `no_findings` must be read together with it.
- Repairs only the formatting of model output. Cut-off JSON is never completed by guessing.

Detection on 14 generated screens (`benchmarks/layout/`). The prompt was chosen on the two `settings` screens; the other 12 were not used for tuning:

| | Settings (tuned on) | 12 other screens |
|---|---|---|
| Faint text | 1/1 | 3/3 |
| Overlapping text | 1/1 | 2/3 |
| Covered button | 0/1 | 1/3 |
| Clean screens with no false alarm | 1/1 | 3/3 |

Known limits: covered buttons are usually missed; only overlap and contrast are checked; text too faint for Vision to read is not reported; the 40-line limit is a guess between 15 (works) and 82 (loops). The first Vision call by a program can take about 25 seconds; later ones take well under a second.

#### Experiment: tiling dense screenshots (not adopted)

Tested on the 3024x1964 `sample_ui.png`, which has no planted defects. Tiles overlapped and boxes without labels were accepted.

| Method | Elements found | False alarms | Time |
|---|---|---|---|
| Whole image, model only | none, abstained | 0 | 10 s |
| 3x2 tiles | 41, with 2 of 6 tiles looping | 6 | 46 s |
| 5x3 tiles | 79, with 2 of 15 tiles looping; terminal text mostly missed | 7 | 49 s |
| macOS Vision text recognition | 82, including most terminal text | 0 | 0.2 s (26 s on first use) |

Most of the model's false alarms were boxes drawn around empty space. With the same `layout.py` checks on the 14 test screens, Vision boxes caught all 4 faint-text defects with no false alarms, but none of the 8 overlaps: it merges or trims colliding text. The two locators are complementary, so the inspector uses both.

### Stage 4: CLI, FastAPI Endpoint & Unit Tests (`cli.py`, `api.py`, `tests/`) — `[ ] In Progress`
- [x] Command line: `./vlm-inspect IMAGE...`, with `--json` and exit codes for scripts.
- [x] Unit tests for the schema, layout checks, inspector, telemetry and command line.
- [ ] FastAPI service (`/health`, `/inspect`).

### Stage 5: Benchmark Sweep & Final Polish (`benchmarks/`, Application Note) — `[ ] Planned`
- Capture real benchmark runs across image sizes and edge cases in `benchmarks/sample_runs.json` and document key trade-offs and failure modes.

### Finding: image size drives latency

One question set on `sample_ui.png` (M5 Pro, two runs per size, model already warm):

| Longest side | Prompt tokens | Time to first token | Small text read correctly |
|---|---|---|---|
| 3024 px (original) | 7637 | 8.3 s | Yes |
| 2016 px | 3461 | 2.8 s | Yes |
| **1512 px (default)** | 1967 | 1.4 s | Yes |
| 1024 px | 965 | 0.6 s | No, wrong package version |
| 768 px | 563 | 0.3 s | No, wrong version and time |

This is one screenshot, so Stage 5 should repeat it on more images. Pass `max_image_side=None` to use the original size.

---

## Quick Start

Run from the project root.

### Inspect a screenshot
```bash
./vlm-inspect src/vlm_inspect/sample_ui.png
```

| Exit code | Meaning |
|---|---|
| 0 | Every check ran and found nothing |
| 1 | At least one defect found |
| 2 | An image could not be inspected, or the command was wrong |
| 3 | Nothing found, but some checks could not run |

The model is never downloaded unless you add `--allow-download` (about 3 GB).

## Development

### 1. Activate the environment
```bash
source src/vlm_inspect/.venv/bin/activate
```

### 2. Run the tests (no model needed)
```bash
python -m pytest
```

### 3. Run the model directly
```bash
PYTHONPATH=src python -c '
import json
from vlm_inspect.runner import LocalVLMRunner

result = LocalVLMRunner().run(
    prompt="Inspect this UI screenshot. List any layout issues or unclear elements.",
    image_path="src/vlm_inspect/sample_ui.png",
    max_tokens=150,
)
print(json.dumps(result.to_dict(), indent=2))
'
```
