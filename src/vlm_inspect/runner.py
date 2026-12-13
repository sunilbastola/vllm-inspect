from __future__ import annotations

import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import psutil
from mlx_vlm import load
from mlx_vlm.generate import stream_generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config


def _rss_mb() -> float:
    """Return current process resident set size (RSS) in megabytes."""
    proc = psutil.Process()
    return round(proc.memory_info().rss / (1024 * 1024), 2)


@dataclass
class Telemetry:
    model_id: str
    image_path: str | None
    load_time_s: float
    ttft_s: float | None
    total_time_s: float
    decode_time_s: float
    output_tokens: int
    tokens_per_sec: float
    rss_before_mb: float
    rss_after_load_mb: float
    rss_after_run_mb: float
    rss_delta_mb: float


@dataclass
class RunResult:
    text: str
    telemetry: Telemetry

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "telemetry": asdict(self.telemetry),
        }


class LocalVLMRunner:
    def __init__(self, model_id: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit") -> None:
        self.model_id = model_id
        self.model: Any = None
        self.processor: Any = None
        self.config: Any = None
        self.load_time_s: float = 0.0
        self.rss_before_load_mb: float = 0.0
        self.rss_after_load_mb: float = 0.0

    def load_model(self) -> float:
        """Load model weights and processor from local cache/Hub once."""
        self.rss_before_load_mb = _rss_mb()
        start = time.perf_counter()
        self.model, self.processor = load(self.model_id)
        self.config = load_config(self.model_id)
        self.load_time_s = round(time.perf_counter() - start, 4)
        self.rss_after_load_mb = _rss_mb()
        return self.load_time_s

    def run(
        self,
        prompt: str,
        image_path: str | Path | None = None,
        max_tokens: int = 200,
        temperature: float = 0.0,
    ) -> RunResult:
        if self.model is None or self.processor is None or self.config is None:
            self.load_model()

        resolved_image: str | None = None
        images: list[str] | None = None
        num_images = 0

        if image_path is not None:
            p = Path(image_path)
            if not p.exists():
                raise FileNotFoundError(f"Image not found: {p}")
            resolved_image = str(p)
            images = [resolved_image]
            num_images = 1

        formatted_prompt = apply_chat_template(
            self.processor,
            self.config,
            prompt,
            num_images=num_images,
        )

        rss_start = _rss_mb()
        start_time = time.perf_counter()
        first_token_time: float | None = None

        chunks: list[str] = []
        chunk_count = 0

        for chunk in stream_generate(
            self.model,
            self.processor,
            formatted_prompt,
            image=images,
            max_tokens=max_tokens,
            temperature=temperature,
        ):
            text_piece = getattr(chunk, "text", str(chunk))
            if not text_piece:
                continue
            now = time.perf_counter()
            if first_token_time is None:
                first_token_time = now
            chunks.append(text_piece)
            chunk_count += 1

        end_time = time.perf_counter()
        rss_end = _rss_mb()

        total_time_s = max(end_time - start_time, 1e-6)
        ttft_s = round(first_token_time - start_time, 4) if first_token_time is not None else None
        decode_time_s = (
            max(end_time - first_token_time, 1e-6)
            if first_token_time is not None
            else total_time_s
        )
        # Approximate token count from emitted stream chunks (good baseline metric for local telemetry)
        tokens_per_sec = round(chunk_count / decode_time_s, 2) if chunk_count > 0 else 0.0

        telemetry = Telemetry(
            model_id=self.model_id,
            image_path=resolved_image,
            load_time_s=self.load_time_s,
            ttft_s=ttft_s,
            total_time_s=round(total_time_s, 4),
            decode_time_s=round(decode_time_s, 4),
            output_tokens=chunk_count,
            tokens_per_sec=tokens_per_sec,
            rss_before_mb=rss_start,
            rss_after_load_mb=self.rss_after_load_mb,
            rss_after_run_mb=rss_end,
            rss_delta_mb=round(rss_end - rss_start, 2),
        )

        return RunResult(text="".join(chunks).strip(), telemetry=telemetry)