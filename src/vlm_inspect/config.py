"""Project defaults."""

MODEL_ID = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"

# Longest image side, in pixels, sent to the model. Measured on sample_ui.png:
# 3024 px -> 8.3 s to first token, 1512 px -> 1.4 s with the same answers,
# 1024 px and below -> small text is misread.
MAX_IMAGE_SIDE = 1512
