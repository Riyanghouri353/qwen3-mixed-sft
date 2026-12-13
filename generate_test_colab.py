"""Generate test image(s) from rg-image-lora-10 in Colab and push to GitHub.

Privacy rules:
- Never displays or prints the generated image.
- GitHub token is read from Colab Secrets (userdata) or GITHUB_TOKEN env.
  It is never printed. Do NOT paste the token in chat.
- Prints only: prompt used, output filename(s), commit hash.

Env:
  PROMPT          required, e.g. "rgstyle, ..."
  NEGATIVE_PROMPT optional
  NUM_IMAGES      default 1
  STEPS           default 30
  GUIDANCE        default 7.5
  SEED            default 42
  GITHUB_REPO     default riyan-dev-786/Model
  GITHUB_BRANCH   default main
  LORA_PATH       default /content/drive/MyDrive/rg-image-lora-10/pytorch_lora_weights.safetensors
"""

import os
import subprocess
import sys
from datetime import datetime, timezone

PROMPT = os.environ.get("PROMPT", "").strip()
if not PROMPT:
    raise SystemExit("Set PROMPT env first.")
if "rgstyle" not in PROMPT:
    PROMPT = f"rgstyle, {PROMPT}"
NEGATIVE = os.environ.get("NEGATIVE_PROMPT", "blurry, low quality, deformed")
NUM_IMAGES = int(os.environ.get("NUM_IMAGES", "1"))
STEPS = int(os.environ.get("STEPS", "30"))
GUIDANCE = float(os.environ.get("GUIDANCE", "7.5"))
SEED = int(os.environ.get("SEED", "42"))
REPO = os.environ.get("GITHUB_REPO", "riyan-dev-786/Model")
BRANCH = os.environ.get("GITHUB_BRANCH", "main")
LORA_PATH = os.environ.get(
    "LORA_PATH",
    "/content/drive/MyDrive/rg-image-lora-10/pytorch_lora_weights.safetensors",
)


def run(cmd, cwd=None, redact=None):
    shown = " ".join(cmd)
    if redact:
        shown = shown.replace(redact, "***")
    print("$", shown, flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def get_token():
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if token:
        return token
    try:
        from google.colab import userdata

        token = userdata.get("GITHUB_TOKEN") or ""
    except Exception:
        token = ""
    if not token:
        raise SystemExit(
            "No GITHUB_TOKEN found. Add it in Colab Secrets (key icon) "
            "with name GITHUB_TOKEN. Do not paste it in chat."
        )
    return token.strip()


def main():
    token = get_token()
    run([sys.executable, "-m", "pip", "install", "-q",
         "diffusers", "transformers<5", "accelerate", "peft", "safetensors"])

    import torch
    from diffusers import StableDiffusionPipeline

    print("loading base model + LoRA...", flush=True)
    pipe = StableDiffusionPipeline.from_pretrained(
        "stable-diffusion-v1-5/stable-diffusion-v1-5",
        torch_dtype=torch.float16,
        safety_checker=None,
    )
    pipe.load_lora_weights(os.path.dirname(LORA_PATH),
                           weight_name=os.path.basename(LORA_PATH))
    pipe.to("cuda")

    out_dir = "/content/rg-test-output"
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    files = []
    for i in range(NUM_IMAGES):
        seed = SEED + i
        generator = torch.Generator(device="cuda").manual_seed(seed)
        image = pipe(
            prompt=PROMPT,
            negative_prompt=NEGATIVE,
            num_inference_steps=STEPS,
            guidance_scale=GUIDANCE,
            width=512,
            height=512,
            generator=generator,
        ).images[0]
        name = f"rgstyle-test-{stamp}-seed{seed}.png"
        image.save(os.path.join(out_dir, name))
        files.append(name)
        print(f"generated {name} (image not displayed)", flush=True)

    clone_dir = "/content/rg-model-repo"
    if os.path.exists(clone_dir):
        run(["rm", "-rf", clone_dir])
    clone_url = f"https://x-access-token:{token}@github.com/{REPO}.git"
    run(["git", "clone", "--depth", "1", "--branch", BRANCH, clone_url, clone_dir],
        redact=token)
    dest = os.path.join(clone_dir, "generated")
    os.makedirs(dest, exist_ok=True)
    for name in files:
        run(["cp", os.path.join(out_dir, name), os.path.join(dest, name)])
    run(["git", "config", "user.email", "rg-test@users.noreply.github.com"], cwd=clone_dir)
    run(["git", "config", "user.name", "rg-test"], cwd=clone_dir)
    run(["git", "add", "generated"], cwd=clone_dir)
    run(["git", "commit", "-m", f"Add rgstyle test image(s) {stamp}"], cwd=clone_dir)
    run(["git", "push", "origin", BRANCH], cwd=clone_dir, redact=token)
    sha = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=clone_dir, text=True
    ).strip()
    print(f"DONE pushed {len(files)} image(s) to {REPO} branch {BRANCH} commit {sha}")
    print("Files:", ", ".join(f"generated/{f}" for f in files))


if __name__ == "__main__":
    main()
