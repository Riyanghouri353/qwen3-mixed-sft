"""Train a small image-generation LoRA on Google Colab (free T4 GPU).

Base model: Stable Diffusion 1.5. Training resolution: 512x512
(500x500 images are center-cropped/resized to 512 by the trainer).

Dataset options:
  1. Google Drive (default): mount Drive, put images in
     MyDrive/rg-image-dataset/
  2. GitHub (private/personal images): set GITHUB_REPO_URL to the repo
     (https://github.com/owner/repo or owner/repo). The script clones the
     repo directly inside Colab and trains from it. Image filenames and
     captions are NOT printed; logs show counts only. In GitHub mode every
     image gets the generic caption "<trigger> image" and no validation
     images are generated unless VALIDATION_PROMPT is explicitly set.
     For a PRIVATE repo, add a Colab Secret named GITHUB_TOKEN (key icon in
     the Colab left sidebar) with a fine-grained token that can read only
     that repo. Never paste the token in chat.

Output (LoRA weights + checkpoints) goes to:
    MyDrive/rg-image-lora/

Environment overrides:
    TRIGGER_WORD       default: rgstyle
    DATASET_DIR        default: /content/drive/MyDrive/rg-image-dataset
    GITHUB_REPO_URL    if set, clone this repo as the dataset instead
    GITHUB_BRANCH      default: main
    GITHUB_SUBDIR      folder inside the repo holding the images (optional)
    OUTPUT_DIR         default: /content/drive/MyDrive/rg-image-lora
    MAX_TRAIN_STEPS    default: 1200
    MAX_IMAGES         default: 0 (all images); set 5 for a small test
    VALIDATION_PROMPT  unset by default (no validation images generated)
"""

import glob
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
GITHUB_REPO_URL = os.environ.get("GITHUB_REPO_URL", "").strip()
GITHUB_BRANCH = os.environ.get("GITHUB_BRANCH", "main").strip() or "main"
GITHUB_SUBDIR = os.environ.get("GITHUB_SUBDIR", "").strip().strip("/")
OUTPUT_DIR = os.environ.get(
    "OUTPUT_DIR", "/content/drive/MyDrive/rg-image-lora")
MAX_TRAIN_STEPS = os.environ.get("MAX_TRAIN_STEPS", "1200")
MAX_IMAGES = int(os.environ.get("MAX_IMAGES", "0") or "0")
GRAD_ACCUM = os.environ.get("GRAD_ACCUM", "4")
VALIDATION_PROMPT = os.environ.get("VALIDATION_PROMPT", "").strip()
PREPARED_DIR = "/content/rg-image-dataset-prepared"
CLONE_DIR = "/content/rg-image-github-dataset"
TRAIN_SCRIPT = "/content/train_text_to_image_lora.py"
TRAIN_SCRIPT_URL = (
    "https://raw.githubusercontent.com/huggingface/diffusers/v0.43.0/"
    "examples/text_to_image/train_text_to_image_lora.py"
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
LOG_PATH = os.path.join(OUTPUT_DIR, "train.log")


def log_line(text="", **_kwargs):
    print(text, flush=True)
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(str(text) + "\n")
    except Exception:
        pass


def run(cmd, redact=()):
    shown = " ".join(cmd)
    for secret in redact:
        if secret:
            shown = shown.replace(secret, "***")
    log_line(f"$ {shown}")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout is not None
    for line in proc.stdout:
        log_line(line.rstrip())
    proc.wait()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def github_token():
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        from google.colab import userdata
        return (userdata.get("GITHUB_TOKEN") or "").strip()
    except Exception:
        return ""


def clone_github_dataset():
    repo = GITHUB_REPO_URL
    if re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
        repo = f"https://github.com/{repo}.git"
    if not repo.startswith("https://github.com/"):
        log_line("GITHUB_REPO_URL must be https://github.com/owner/repo "
              "or owner/repo.")
        sys.exit(3)
    if not repo.endswith(".git"):
        repo += ".git"

    token = github_token()
    clone_url = repo
    if token:
        clone_url = repo.replace(
            "https://github.com/",
            f"https://x-access-token:{token}@github.com/", 1)

    if os.path.isdir(CLONE_DIR):
        shutil.rmtree(CLONE_DIR)
    log_line("cloning dataset repo inside Colab (filenames not printed)...",
          flush=True)
    run(["git", "clone", "--depth", "1", "--branch", GITHUB_BRANCH,
         clone_url, CLONE_DIR], redact=(token,))

    source_dir = CLONE_DIR
    if GITHUB_SUBDIR:
        source_dir = os.path.normpath(os.path.join(CLONE_DIR, GITHUB_SUBDIR))
        if not source_dir.startswith(CLONE_DIR) or \
                not os.path.isdir(source_dir):
            log_line("GITHUB_SUBDIR not found inside the repo.")
            sys.exit(3)
    return source_dir


def clean_caption_from_name(path):
    stem = os.path.splitext(os.path.basename(path))[0]
    words = re.sub(r"[_-]+", " ", stem)
    words = re.sub(r"\b(img|image|photo|pic|dsc)\s*\d*\b", "", words,
                   flags=re.IGNORECASE)
    words = re.sub(r"\s+", " ", words).strip()
    if len(words) >= 3 and not words.isdigit():
        return f"{TRIGGER}, {words}"
    return f"{TRIGGER} image"


def prepare_dataset(source_dir, private_mode):
    images = []
    for root, _dirs, files in os.walk(source_dir):
        if ".git" in root.split(os.sep):
            continue
        for name in sorted(files):
            if os.path.splitext(name)[1].lower() in IMAGE_EXTS:
                images.append(os.path.join(root, name))

    if MAX_IMAGES > 0:
        images = images[:MAX_IMAGES]

    if len(images) == 0 or (len(images) < 10 and MAX_IMAGES == 0):
        log_line(f"ONLY {len(images)} IMAGES FOUND in the dataset source.")
        log_line("Add at least 20 good images of the same style/subject, "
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
        if private_mode:
            # Personal dataset: generic caption only. Filenames and any
            # caption files are never read into logs or metadata.
            caption = f"{TRIGGER} image"
        else:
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

    log_line(f"dataset ready: {len(rows)} images, trigger word: {TRIGGER}",
          flush=True)
    return len(rows)


def latest_checkpoint():
    checkpoints = []
    for path in glob.glob(os.path.join(OUTPUT_DIR, "checkpoint-*")):
        suffix = os.path.basename(path).rsplit("-", 1)[-1]
        if suffix.isdigit():
            checkpoints.append((int(suffix), path))
    if not checkpoints:
        return ""
    return max(checkpoints)[1]


def main():
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None and not torch.cuda.is_available():
        log_line("NO GPU: connect a Colab T4 GPU runtime first. "
              "Do not train this on CPU.")
        sys.exit(2)

    private_mode = bool(GITHUB_REPO_URL)
    if private_mode:
        source_dir = clone_github_dataset()
    else:
        if not os.path.isdir(DATASET_DIR):
            os.makedirs(DATASET_DIR, exist_ok=True)
            log_line(f"DATASET FOLDER CREATED: {DATASET_DIR}")
            log_line("Put 20-100 training images there, then re-run.")
            sys.exit(3)
        source_dir = DATASET_DIR

    try:
        prepare_dataset(source_dir, private_mode)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        run([sys.executable, "-m", "pip", "install", "-q", "-U",
             "--no-deps", "diffusers==0.43.0"])
        run([sys.executable, "-m", "pip", "install", "-q",
             "accelerate", "peft", "datasets",
             "bitsandbytes", "safetensors", "tensorboard",
             "huggingface_hub>=0.34", "torchao>=0.15"])

        log_line(f"downloading trainer: {TRAIN_SCRIPT_URL}", flush=True)
        urllib.request.urlretrieve(TRAIN_SCRIPT_URL, TRAIN_SCRIPT)

        cmd = [
            sys.executable, "-u", TRAIN_SCRIPT,
            "--pretrained_model_name_or_path=stable-diffusion-v1-5/stable-diffusion-v1-5",
            f"--train_data_dir={PREPARED_DIR}",
            "--caption_column=text",
            f"--resolution={os.environ.get('RESOLUTION', '512')}",
            "--center_crop",
            "--train_batch_size=1",
            f"--gradient_accumulation_steps={GRAD_ACCUM}",
            "--gradient_checkpointing",
            f"--max_train_steps={MAX_TRAIN_STEPS}",
            f"--learning_rate={os.environ.get('LEARNING_RATE', '1e-4')}",
            "--lr_scheduler=cosine",
            "--lr_warmup_steps=0",
            f"--output_dir={OUTPUT_DIR}",
            "--mixed_precision=fp16",
            "--use_8bit_adam",
            f"--rank={os.environ.get('RANK', '16')}",
            "--snr_gamma=5.0",
            "--noise_offset=0.1",
            "--seed=42",
            f"--checkpointing_steps={os.environ.get('CHECKPOINT_STEPS', '200')}",
            "--report_to=tensorboard",
        ]
        resume = latest_checkpoint()
        if resume:
            log_line(f"resuming from checkpoint: {os.path.basename(resume)}",
                  flush=True)
            cmd.append(f"--resume_from_checkpoint={resume}")
        if VALIDATION_PROMPT:
            cmd += [
                f"--validation_prompt={VALIDATION_PROMPT}",
                "--num_validation_images=4",
                "--validation_epochs=5",
            ]
        run(cmd)
    finally:
        # Personal images should not linger in the runtime after training.
        shutil.rmtree(PREPARED_DIR, ignore_errors=True)
        shutil.rmtree(CLONE_DIR, ignore_errors=True)

    log_line(f"DONE image LoRA saved to {OUTPUT_DIR}", flush=True)
    log_line(f"Use the trigger word '{TRIGGER}' in prompts to activate it.",
          flush=True)


if __name__ == "__main__":
    main()
