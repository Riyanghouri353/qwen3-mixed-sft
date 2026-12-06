"""Merge the finished rg-1 LoRA adapter into the Qwen3-4B base model and
convert it to GGUF (Q4_K_M, ~2.5 GB) for offline phone use.

Run on Google Colab (T4 GPU). The notebook must mount Google Drive first
(cell 0: drive.mount('/content/drive')) — the .gguf file is copied to
MyDrive/rg-1/rg-1-q4_k_m.gguf at the end.

Steps:
  1. Load the full BF16 base model Qwen/Qwen3-4B-Instruct-2507 on GPU.
  2. Load the rg-1 adapter from the Hub (Riyan-786/rg-1) and merge it.
  3. Save the merged model (temporary, deleted after conversion).
  4. Clone llama.cpp and convert the merged model to GGUF Q4_K_M.
  5. Copy the .gguf to Google Drive and print its size + SHA256.

Only the .gguf is kept on Drive — the merged BF16 model (~8 GB) would not
fit next to the training checkpoints in the 15 GB free Drive.
"""

import gc
import hashlib
import os
import shutil
import subprocess
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ADAPTER_REPO = "Riyan-786/rg-1"
MERGED_DIR = "/content/merged"
GGUF_OUT = "/content/rg-1-q4_k_m.gguf"
DRIVE_DIR = "/content/drive/MyDrive/rg-1"
DRIVE_GGUF = os.path.join(DRIVE_DIR, "rg-1-q4_k_m.gguf")


def run(cmd, **kw):
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, **kw)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if not os.path.isdir(DRIVE_DIR):
        print("DRIVE NOT MOUNTED: mount Google Drive first (cell 0), then re-run.")
        sys.exit(2)
    if not torch.cuda.is_available():
        print("NO GPU: this merge needs a GPU (run on a Colab T4 runtime).")
        sys.exit(2)
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Load the BF16 base model on GPU.
    print("loading base model...", flush=True)
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_REPO)

    # 2. Load the adapter and merge it into the base.
    print("loading adapter and merging...", flush=True)
    model = PeftModel.from_pretrained(base, ADAPTER_REPO)
    merged = model.merge_and_unload()
    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Save the merged model (temporary).
    print("saving merged model...", flush=True)
    merged.save_pretrained(MERGED_DIR, safe_serialization=True)
    tokenizer.save_pretrained(MERGED_DIR)
    del merged
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Convert to GGUF Q4_K_M with llama.cpp.
    if not os.path.isdir("/content/llama.cpp"):
        run(["git", "clone", "--depth", "1",
             "https://github.com/ggerganov/llama.cpp.git", "/content/llama.cpp"])
    req = "/content/llama.cpp/requirements/requirements-convert-hf-to-gguf.txt"
    if os.path.exists(req):
        run([sys.executable, "-m", "pip", "install", "-q", "-r", req])
    run([sys.executable, "/content/llama.cpp/convert_hf_to_gguf.py",
         MERGED_DIR, "--outfile", GGUF_OUT, "--outtype", "q4_k_m"])

    size = os.path.getsize(GGUF_OUT)
    digest = sha256(GGUF_OUT)
    print(f"GGUF ready: {GGUF_OUT} ({size} bytes, sha256 {digest})", flush=True)

    # 5. Copy to Google Drive; delete the 8 GB merged model afterwards.
    shutil.copy(GGUF_OUT, DRIVE_GGUF)
    assert os.path.getsize(DRIVE_GGUF) == size, "Drive copy size mismatch"
    print(f"copied to Drive: {DRIVE_GGUF}", flush=True)
    shutil.rmtree(MERGED_DIR, ignore_errors=True)
    print(f"DONE rg-1-q4_k_m.gguf {size} bytes sha256 {digest}", flush=True)


if __name__ == "__main__":
    main()
