from pathlib import Path

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

model_id = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
model, processor = load(model_id)
config = load_config(model_id)

image_path = str(Path(__file__).with_name("sample_ui.png"))
prompt = "List any UI or layout issues visible in this screenshot."

formatted_prompt = apply_chat_template(
    processor,
    config,
    prompt,
    num_images=1,
)
output = generate(
    model,
    processor,
    formatted_prompt,
    image=[image_path],
    max_tokens=200,
    temperature=0.0,
    verbose=False,
)
print(output)