"""Run rg-image-lora-10 Gradio UI inside Colab with a temporary share link.

Prints only the public Gradio URL. Images are generated in the user's
browser session; this script never displays them in the notebook output.
"""

import os

import gradio as gr
import torch
from diffusers import StableDiffusionPipeline

LORA_PATH = os.environ.get(
    "LORA_PATH",
    "/content/drive/MyDrive/rg-image-lora-10/pytorch_lora_weights.safetensors",
)

print("loading base model + LoRA on GPU...", flush=True)
pipe = StableDiffusionPipeline.from_pretrained(
    "stable-diffusion-v1-5/stable-diffusion-v1-5",
    torch_dtype=torch.float16,
    safety_checker=None,
)
pipe.load_lora_weights(os.path.dirname(LORA_PATH),
                       weight_name=os.path.basename(LORA_PATH))
pipe.to("cuda")
print("model ready", flush=True)


def generate(prompt, negative_prompt, steps, guidance, seed):
    prompt = (prompt or "").strip()
    if "rgstyle" not in prompt:
        prompt = f"rgstyle, {prompt}" if prompt else "rgstyle image"
    generator = torch.Generator(device="cuda").manual_seed(int(seed))
    return pipe(
        prompt=prompt,
        negative_prompt=negative_prompt or None,
        num_inference_steps=int(steps),
        guidance_scale=float(guidance),
        width=512,
        height=512,
        generator=generator,
    ).images[0]


demo = gr.Interface(
    fn=generate,
    inputs=[
        gr.Textbox(label="Prompt", placeholder="rgstyle, ..."),
        gr.Textbox(label="Negative prompt", value="blurry, low quality, deformed"),
        gr.Slider(10, 50, value=30, step=1, label="Steps"),
        gr.Slider(1, 15, value=7.5, step=0.5, label="Guidance"),
        gr.Number(value=42, precision=0, label="Seed"),
    ],
    outputs=gr.Image(label="Generated image"),
    title="rg-image-lora-10 Colab test",
    description="Trigger word: rgstyle",
)

if __name__ == "__main__":
    demo.launch(share=True)
