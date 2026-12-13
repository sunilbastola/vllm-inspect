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

### Stage 2: Telemetry & `LocalVLMRunner` (`runner.py`) — `[x] In Progress / Ready to Verify`
- Implemented `LocalVLMRunner` in `src/m5_vlm_inspect/runner.py` using `stream_generate` to track:
  - Model load time (`load_time_s`) and RSS memory delta across model loading
  - Time-to-First-Token (`ttft_s`), total time, decode time, and output token rate (`tokens_per_sec`)
  - Process RSS memory before and after inference (`rss_before_mb`, `rss_after_run_mb`, `rss_delta_mb`)

### Stage 3: Structured Output Schema, Repair & Fallback (`schema.py`) — `[ ] Next`
- Add strict output schema validation and deterministic fallback/repair handling for malformed JSON or low-confidence/ambiguous inputs.

### Stage 4: CLI, FastAPI Endpoint & Unit Tests (`cli.py`, `api.py`, `tests/`) — `[ ] Planned`
- Expose a clean CLI and minimal FastAPI service (`/health`, `/inspect`) and add `pytest` coverage for schema validation, fallbacks, and telemetry calculations.

### Stage 5: Benchmark Sweep & Final Polish (`benchmarks/`, Application Note) — `[ ] Planned`
- Capture real benchmark runs across image sizes and edge cases in `benchmarks/sample_runs.json` and document key trade-offs and failure modes.

---

## Quick Start (Current Stage)

### 1. Activate Environment & Check Git Hygiene
```bash
source .venv/bin/activate
git status --short
```

### 2. Run Telemetry Check (runner.py)

```bash PYTHONPATH=src python -c '
import json
from m5_vlm_inspect.runner import LocalVLMRunner

runner = LocalVLMRunner()
res = runner.run(
    prompt="Inspect this UI screenshot. List any layout issues or unclear elements.",
    image_path="sample_ui.png",
    max_tokens=150,
    temperature=0.0,
)
print(json.dumps(res.telemetry.__dict__, indent=2))
print("\n--- OUTPUT ---\n", res.text[:400])
'
```

