"""Train a small image-generation LoRA on Google Colab (free T4 GPU).

Base model: Stable Diffusion 1.5. Training resolution: 512x512
(500x500 images are center-cropped/resized to 512 by the trainer).

Before running, mount Google Drive in the notebook and put training images in:
    MyDrive/rg-image-dataset/
Optional: put a same-name .txt caption next to each image
(e.g. img001.jpg + img001.txt). Without captions, the trigger word is used.

Output (LoRA weights + checkpoints + validation images) goes to:
    MyDrive/rg-image-lora/

Environment overrides:
    TRIGGER_WORD       default: rgstyle
    DATASET_DIR        default: /content/drive/MyDrive/rg-image-dataset
    OUTPUT_DIR         default: /content/drive/MyDrive/rg-image-lora
    MAX_TRAIN_STEPS    default: 1200
    VALIDATION_PROMPT  default: "<trigger>, a high quality detailed image"
"""

import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request

TRIGGER = os.environ.get("TRIGGER_WORD", "rgstyle")
DATASET_DIR = os.environ.get(
    "DATASET_DIR", "/content/drive/MyDrive/rg-image-dataset")
OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR", "/content/drive/MyDrive/rg-image-lora")
MAX_TRAIN_STEPS = os.environ.get("MAX_TRAIN_STEPS", "1200")
VALIDATION_PROMPT = os.environ.get(
    "VALIDATION_PROMPT", f"{TRIGGER}, a high quality detailed image")
PREPARED_DIR = "/content/rg-image-dataset-prepared"
TRAIN_SCRIPT = "/content/train_text_to_image_lora.py"
TRAIN_SCRIPT_URL = (
    "https://raw.githubusercontent.com/huggingface/diffusers/main/"
    "examples/text_to_image/train_text_to_image_lora.py"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def run(cmd):
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def clean_caption_from_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    words = re.sub(r"[_-]+", " ", stem)
    words = re.sub(r"\b(img|image|photo|pic|dsc)\s*\d*\b", "", words,
                   flags=re.IGNORECASE)
    words = re.sub(r"\s+", " ", words).strip()
    if len(words) >= 3 and not words.isdigit():
        return f"{TRIGGER}, {words}"
    return f"{TRIGGER} image"


def prepare_dataset():
    if not os.path.isdir(DATASET_DIR):
        os.makedirs(DATASET_DIR, exist_ok=True)
        print(f"DATASET FOLDER CREATED: {DATASET_DIR}")
        print("Put 20-100 training images there, then re-run this script.")
        sys.exit(3)

    images = []
    for root, _dirs, files in os.walk(DATASET_DIR):
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                images.append(os.path.join(root, name))

    if len(images) < 10:
        print(f"ONLY {len(images)} IMAGES FOUND in {DATASET_DIR}.")
        print("Add at least 20 good images of the same style/subject, "
              "then re-run.")
        sys.exit(3)

    if os.path.isdir(PREPARED_DIR):
        shutil.rmtree(PREPARED_DIR)
    os.makedirs(PREPARED_DIR)

    rows = []
    for i, src in enumerate(images):
        ext = os.path.splitext(src)[1].lower()
        dst_name = f"img{i:04d}{ext}"
        shutil.copy(src, os.path.join(PREPARED_DIR, dst_name))
        caption_path = os.path.splitext(src)[0] + ".txt"
        if os.path.exists(caption_path):
            with open(caption_path, encoding="utf-8") as f:
                caption = f.read().strip()
            if TRIGGER not in caption:
                caption = f"{TRIGGER}, {caption}"
        else:
            caption = clean_caption_from_name(src)
        rows.append({"file_name": dst_name, "text": caption})

    with open(os.path.join(PREPARED_DIR, "metadata.jsonl"), "w",
              encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")

    print(f"dataset ready: {len(rows)} images, trigger word: {TRIGGER}",
          flush=True)
    return len(rows)


def main():
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and not torch.cuda.is_available():
        print("NO GPU: connect a Colab T4 GPU runtime first. "
              "Do not train this on CPU.")
        sys.exit(2)

    prepare_dataset()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    run([sys.executable, "-m", "pip", "install", "-q",
         "diffusers", "transformers", "accelerate", "peft", "datasets",
         "bitsandbytes", "safetensors", "tensorboard"])

    print(f"downloading trainer: {TRAIN_SCRIPT_URL}", flush=True)
    urllib.request.urlretrieve(TRAIN_SCRIPT_URL, TRAIN_SCRIPT)

    cmd = [
        sys.executable, TRAIN_SCRIPT,
        "--pretrained_model_name_or_path=runwayml/stable-diffusion-v1-5",
        f"--train_data_dir={PREPARED_DIR}",
        "--caption_column=text",
        "--resolution=512",
        "--center_crop",
        "--train_batch_size=1",
        "--gradient_accumulation_steps=4",
        "--gradient_checkpointing",
        f"--max_train_steps={MAX_TRAIN_STEPS}",
        "--learning_rate=1e-4",
        "--lr_scheduler=cosine",
        "--lr_warmup_steps=0",
        f"--output_dir={OUTPUT_DIR}",
        "--mixed_precision=fp16",
        "--use_8bit_adam",
        "--rank=16",
        "--snr_gamma=5.0",
        "--noise_offset=0.1",
        "--seed=42",
        "--checkpointing_steps=200",
        f"--validation_prompt={VALIDATION_PROMPT}",
        "--num_validation_images=4",
        "--validation_epochs=5",
        "--report_to=tensorboard",
    ]
    run(cmd)
    print(f"DONE image LoRA saved to {OUTPUT_DIR}", flush=True)
    print(f"Use the trigger word '{TRIGGER}' in prompts to activate it.",
          flush=True)


if __name__ == "__main__":
    main()
