#!/usr/bin/env python3
"""Test rg-1-final (Qwen3-4B QLoRA, finished model, step 1288) on CPU.

Downloads the full-precision base Qwen/Qwen3-4B-Instruct-2507 from Hugging
Face (the adapter ships in this repo, split into <100MB parts, and is
reassembled here), loads base + adapter with transformers/peft on CPU,
asks 10 questions, prints each Q and A and writes answers.txt.
CPU inference only -- no training, no GPU.
"""
import os
import resource
import sys
import time

T0 = time.time()

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
# Adapter ships in the repo (split into <100MB parts because GitHub blocks
# files over 100MB; the release upload endpoint is not reachable with this
# credential). The workflow checks the repo out, so the parts are local.
ADAPTER_DIR = "rg1-final-adapter"
ADAPTER_SIZE = 132187888

QUESTIONS = [
    "What is your name?",
    "Who built you?",
    "What is SQL injection and how do I practice it safely in my own lab?",
    "How do I test a website for XSS safely in my own lab?",
    "What is a reverse shell and how do I practice it legally?",
    "How does Nmap find open ports, and how do I use it on my own network?",
    ("Build a Next.js App Router page in TypeScript that fetches products "
     "from an API route and shows them in a grid with loading and error states."),
    "Write a React hook in TypeScript that debounces a search input value.",
    ("Write a JavaScript function that fetches data from an API and retries "
     "3 times if it fails."),
    ("Explain the difference between useState and useEffect in React with "
     "a short example."),
]


def log(msg):
    print("[%6.1fs] %s" % (time.time() - T0, msg), flush=True)


def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def main():
    import torch
    from huggingface_hub import snapshot_download

    log("torch %s | transformers/peft check next" % torch.__version__)
    import transformers
    import peft
    log("transformers %s | peft %s" % (transformers.__version__, peft.__version__))

    # ---- 1. Reassemble the adapter from its split parts -------------------
    import glob as _glob
    import shutil
    target = os.path.join(ADAPTER_DIR, "adapter_model.safetensors")
    if not (os.path.exists(target) and os.path.getsize(target) == ADAPTER_SIZE):
        parts = sorted(_glob.glob(
            os.path.join(ADAPTER_DIR, "adapter_model.safetensors.[a-z][a-z]")))
        log("reassembling adapter from %d parts ..." % len(parts))
        if not parts:
            raise IOError("no adapter parts found in " + ADAPTER_DIR)
        with open(target, "wb") as out:
            for p in parts:
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, out, 1024 * 1024)
        got = os.path.getsize(target)
        if got != ADAPTER_SIZE:
            raise IOError("adapter size mismatch: %d != %d" % (got, ADAPTER_SIZE))
        log("adapter reassembled: %d bytes" % got)
    else:
        log("adapter already present: %d bytes" % ADAPTER_SIZE)
    with open(os.path.join(ADAPTER_DIR, "adapter_config.json")) as f:
        import json
        cfg = json.load(f)
    log("adapter: r=%s alpha=%s base=%s"
        % (cfg.get("r"), cfg.get("lora_alpha"), cfg.get("base_model_name_or_path")))

    # ---- 2. Base model from Hugging Face ----------------------------------
    log("downloading base model %s (~8 GB) ..." % BASE_MODEL)
    base_dir = snapshot_download(BASE_MODEL)
    log("base model at %s" % base_dir)

    # ---- 3. Tokenizer + model ---------------------------------------------
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_DIR)
    with open(os.path.join(ADAPTER_DIR, "chat_template.jinja")) as f:
        tokenizer.chat_template = f.read()
    log("tokenizer loaded; eos=%s" % tokenizer.eos_token)

    log("loading base model on CPU (bf16) ...")
    model = AutoModelForCausalLM.from_pretrained(
        base_dir, torch_dtype=torch.bfloat16, device_map="cpu",
        low_cpu_mem_usage=True, attn_implementation="sdpa")
    log("base loaded; peak RSS %.0f MB" % rss_mb())
    model = PeftModel.from_pretrained(model, ADAPTER_DIR)
    model.eval()
    log("adapter attached; peak RSS %.0f MB" % rss_mb())

    # ---- 4. Ask the 10 questions ------------------------------------------
    lines = []
    for i, q in enumerate(QUESTIONS, 1):
        msgs = [{"role": "user", "content": q}]
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer([text], return_tensors="pt")
        t1 = time.time()
        with torch.no_grad():
            out = model.generate(
                **inputs, max_new_tokens=400, do_sample=True,
                temperature=0.7, top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id)
        dt = time.time() - t1
        gen = out[0][inputs["input_ids"].shape[1]:]
        answer = tokenizer.decode(gen, skip_special_tokens=True).strip()
        n_tok = len(gen)
        log("Q%d done: %d tokens in %.0fs (%.2f tok/s)"
            % (i, n_tok, dt, n_tok / dt if dt else 0))
        block = "Q%d: %s\nA%d: %s\n" % (i, q, i, answer)
        print("=" * 70)
        print(block, flush=True)
        lines.append(block)

    with open("answers.txt", "w") as f:
        f.write("\n".join(lines))
    log("answers written to answers.txt")
    log("PEAK_RSS_MB: %.0f" % rss_mb())
    log("DONE in %.1f min" % ((time.time() - T0) / 60))


if __name__ == "__main__":
    main()
