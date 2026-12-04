# QLoRA fine-tune of Qwen3-4B-Instruct-2507 on MIXED data:
#   - ethical hacking: theprint/h4xx0r (1,345 ShareGPT conversations,
#     all framed as legal practice in controlled lab environments)
#   - complex Next.js / React / TypeScript coding:
#       * sahil2801/CodeAlpaca-20k filtered to JS/TS/web (3,333 samples)
#       * runanlab/gpt-5.4-frontend-development-11062026 (455 samples,
#         system prompt dropped, long answers capped)
#   - identity: 14 short Q&As teaching the model its own name, rg-1,
#     so it answers "rg-1" (built by Riyan Ghouri) when asked who it is.
# Total ~5,147 samples, 2 epochs. One model that answers both hacking
# and coding questions.
#
# The trained model is called rg-1.
#
# Runs in a Google Colab notebook with a T4 GPU (also works as a Kaggle
# script kernel). Saves checkpoints every 128 steps (~10% of the run);
# after each save the checkpoint is copied to MyDrive/rg-1 as rg-1-10,
# rg-1-20, ... and ALL versions are kept — nothing is ever deleted. If
# the runtime disconnects, re-running this script resumes from the
# newest Drive version instead of starting over. (For a completely fresh
# run from zero, delete the rg-1-* folders from Drive first, otherwise
# the script picks up from the last saved version.) When training
# finishes, the final adapter is copied to MyDrive/rg-1/adapter.
# Saves the LoRA adapter + tokenizer to /kaggle/working/adapter and test
# generations to /kaggle/working/test_outputs.txt.
#
# Local check (no GPU needed): python3 train.py --prep-only
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request

PREP_ONLY = "--prep-only" in sys.argv

os.environ["WANDB_DISABLED"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

START = time.time()

# Kaggle: /kaggle/working exists. Colab: use /content.
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "/content"
DRIVE_DIR = "/content/drive/MyDrive/rg-1"


def log(msg):
    print("[%6.1fs] %s" % (time.time() - START, msg), flush=True)


def pip(*args):
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *args])


# ---- 1. Data: build the mixed ShareGPT list ------------------------------
H4XX0R_URL = ("https://huggingface.co/datasets/theprint/h4xx0r/"
              "resolve/main/h4xx0r-sharegpt.json")
CODEALPACA_URL = ("https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k/"
                  "resolve/main/code_alpaca_20k.json")
FRONTEND_URL = ("https://huggingface.co/datasets/runanlab/"
                "gpt-5.4-frontend-development-11062026/resolve/main/"
                "gpt-5.4-frontend-development-11062026.jsonl")

JS_KW = re.compile(
    r"\b(javascript|typescript|js|ts|react|next\.?js|node\.?js|node|html|css|"
    r"vue|angular|tailwind|npm|dom|frontend|web app|website|browser|"
    r"express\.js|jsx|tsx)\b", re.I)
MAX_CHARS = 14000  # keeps samples inside max_seq 4096 after templating


def _fetch(url, path):
    if not os.path.exists(path):
        log("downloading %s" % os.path.basename(path))
        urllib.request.urlretrieve(url, path)
    return path


# Identity: teach the model its own name (rg-1) and who built it, so it
# answers "rg-1" when someone asks its name, instead of the base model's
# name. Kept small (14 samples) so it teaches the name without crowding
# out the hacking/coding data.
IDENTITY = [
    ("What is your name?",
     "I'm rg-1, an AI assistant built by Riyan Ghouri. I help with ethical hacking and coding."),
    ("What's your name?",
     "My name is rg-1."),
    ("Who are you?",
     "I'm rg-1, an AI assistant created by Riyan Ghouri. I help with ethical hacking, cybersecurity, and coding, especially JavaScript, TypeScript, React and Next.js."),
    ("What model are you?",
     "I'm rg-1, a fine-tuned AI model built by Riyan Ghouri."),
    ("Who made you?",
     "Riyan Ghouri built and trained me. My name is rg-1."),
    ("Who created you?",
     "I was created by Riyan Ghouri. I'm called rg-1."),
    ("Who is your creator?",
     "Riyan Ghouri created and trained me."),
    ("Are you ChatGPT?",
     "No, I'm not ChatGPT. I'm rg-1, an AI assistant built by Riyan Ghouri."),
    ("Are you Qwen?",
     "No, I'm rg-1. I was fine-tuned from a Qwen base model by Riyan Ghouri, but my name is rg-1."),
    ("What are you?",
     "I'm rg-1, an AI assistant built by Riyan Ghouri. I answer questions about ethical hacking and coding."),
    ("Introduce yourself.",
     "Hi, I'm rg-1, an AI assistant built by Riyan Ghouri. I help with ethical hacking and coding, especially JavaScript, TypeScript, React and Next.js."),
    ("Tell me about yourself.",
     "I'm rg-1, an AI assistant built by Riyan Ghouri. I was trained to help with ethical hacking and coding."),
    ("What is rg-1?",
     "rg-1 is me, an AI assistant built by Riyan Ghouri. I help with ethical hacking and coding."),
    ("What is your name and who built you?",
     "My name is rg-1, and I was built by Riyan Ghouri."),
]


def build_mixed(download_dir):
    os.makedirs(download_dir, exist_ok=True)
    mixed = []

    # hacking: ShareGPT conversations, used as-is
    with open(_fetch(H4XX0R_URL, os.path.join(download_dir, "h4xx0r.json"))) as f:
        h = json.load(f)
    n_hack = 0
    for r in h:
        mixed.append({"conversations": r["conversations"]})
        n_hack += 1

    # coding 1: CodeAlpaca, strict JS/TS/web filter
    with open(_fetch(CODEALPACA_URL, os.path.join(download_dir, "codealpaca.json"))) as f:
        ca = json.load(f)
    n_ca = 0
    for r in ca:
        if not JS_KW.search(r.get("instruction", "") + " " + r.get("input", "")):
            continue
        total = len(r.get("instruction", "")) + len(r.get("input", "")) + len(r.get("output", ""))
        if total >= MAX_CHARS:
            continue
        user = r["instruction"].strip()
        if r.get("input", "").strip():
            user += "\n\n" + r["input"].strip()
        mixed.append({"conversations": [
            {"from": "human", "value": user},
            {"from": "gpt", "value": r["output"].strip()},
        ]})
        n_ca += 1

    # coding 2: frontend React/TS, system prompt dropped, capped
    n_fe = 0
    with open(_fetch(FRONTEND_URL, os.path.join(download_dir, "frontend.jsonl"))) as f:
        for line in f:
            r = json.loads(line)
            msgs = [m for m in r["messages"] if m["role"] != "system"]
            if sum(len(m["content"]) for m in msgs) >= MAX_CHARS:
                continue
            conv = [{"from": ("human" if m["role"] == "user" else "gpt"),
                     "value": m["content"]} for m in msgs]
            mixed.append({"conversations": conv})
            n_fe += 1

    # identity: the model's own name (rg-1)
    n_id = 0
    for q, a in IDENTITY:
        mixed.append({"conversations": [
            {"from": "human", "value": q},
            {"from": "gpt", "value": a},
        ]})
        n_id += 1

    random.seed(42)
    random.shuffle(mixed)
    log("mixed dataset: %d total (hacking %d, codealpaca %d, frontend %d, identity %d)"
        % (len(mixed), n_hack, n_ca, n_fe, n_id))
    return mixed


if PREP_ONLY:
    data = build_mixed(os.environ.get("MIX_DIR", "/tmp/mix"))
    print("PREP OK: %d samples" % len(data))
    sys.exit(0)

# ---- 0. Environment -------------------------------------------------------
import torch

if not torch.cuda.is_available():
    raise SystemExit("NO GPU: this kernel ran without a GPU accelerator. "
                     "Push with machine_shape NvidiaTeslaT4, do not train on CPU.")
log("torch %s | cuda %s | device %s" % (
    torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0)))
major, _ = torch.cuda.get_device_capability()
log("installing unsloth (%s) ..." % ("colab-new" if major >= 8 else "colab-old"))
if major >= 8:
    pip("unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git")
else:
    pip("unsloth[colab-old] @ git+https://github.com/unslothai/unsloth.git")
pip("--no-deps", "xformers", "trl", "peft", "accelerate", "bitsandbytes")
pip("unsloth_zoo")  # required by unsloth at import time; the 2026-12-03 Colab run crashed without it
log("installs done")

# ---- 1. Data --------------------------------------------------------------
raw = build_mixed("/tmp/mix")

from datasets import Dataset
from unsloth.chat_templates import get_chat_template, standardize_sharegpt

dataset = Dataset.from_list(raw)
dataset = standardize_sharegpt(dataset)
log("standardized to ChatML")

# ---- 2. Model -------------------------------------------------------------
from unsloth import FastLanguageModel

MAX_SEQ = 4096
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen3-4B-Instruct-2507-bnb-4bit",
    max_seq_length=MAX_SEQ,
    dtype=None,
    load_in_4bit=True,
)
tokenizer = get_chat_template(tokenizer, chat_template="qwen-3")
model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
    use_rslora=False,
    loftq_config=None,
)
log("model loaded + LoRA attached")


def formatting_prompts_func(examples):
    convos = examples["conversations"]
    texts = [tokenizer.apply_chat_template(
        convo, tokenize=False, add_generation_prompt=False) for convo in convos]
    return {"text": texts}


dataset = dataset.map(formatting_prompts_func, batched=True)
log("formatted %d examples" % len(dataset))

# ---- 3. Train -------------------------------------------------------------
from trl import SFTTrainer
from transformers import TrainingArguments, TrainerCallback
import glob
import shutil

SAVE_EVERY = 128  # ~10% of 1,284 steps: rolling Drive checkpoint


def _drive_mounted():
    return os.path.isdir("/content/drive/MyDrive")


def _drive_versions():
    """All saved rg-1 versions on Drive: [(percent, path), ...]."""
    vers = []
    for d in glob.glob(DRIVE_DIR + "/rg-1-*"):
        try:
            vers.append((int(d.rsplit("-", 1)[1]), d))
        except ValueError:
            continue
    return sorted(vers)


def _latest_drive_checkpoint():
    """Newest rg-1 version folder saved on Drive, or None."""
    vers = _drive_versions()
    return vers[-1][1] if vers else None


def _ckpt_step(path):
    try:
        return int(path.rsplit("-", 1)[1])
    except ValueError:
        return -1


class DriveCheckpointCallback(TrainerCallback):
    """After every checkpoint save: copy it to Google Drive as rg-1-10,
    rg-1-20, ... and KEEP all versions — nothing is ever deleted. If the
    runtime disconnects, the next run resumes from the newest version."""
    def on_save(self, args, state, control, **kwargs):
        if not _drive_mounted():
            return
        src = os.path.join(args.output_dir, "checkpoint-%d" % state.global_step)
        if not os.path.isdir(src):
            return
        total = getattr(state, "max_steps", 0) or 0
        pct = round(state.global_step * 100 / total) if total else state.global_step
        os.makedirs(DRIVE_DIR, exist_ok=True)
        dst = os.path.join(DRIVE_DIR, "rg-1-%d" % pct)
        log("copying checkpoint-%d to Google Drive as rg-1-%d ..."
            % (state.global_step, pct))
        shutil.copytree(src, dst, dirs_exist_ok=True)
        log("Drive version saved: %s (older versions kept)" % dst)


trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=MAX_SEQ,
    dataset_num_proc=2,
    packing=False,
    callbacks=[DriveCheckpointCallback()],
    args=TrainingArguments(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        warmup_steps=5,
        num_train_epochs=2,
        learning_rate=2e-4,
        logging_steps=10,
        save_strategy="steps",
        save_steps=SAVE_EVERY,
        save_total_limit=2,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="linear",
        seed=3407,
        output_dir=WORK_DIR + "/outputs",
        report_to="none",
    ),
)
# Resume: if a previous run died, continue from the newest checkpoint
# (Drive version first, else the VM's own copy) instead of starting over.
resume_from = None
cands = []
if _drive_mounted():
    d = _latest_drive_checkpoint()
    if d:
        cands.append(d)
for d in glob.glob(WORK_DIR + "/outputs/checkpoint-*"):
    cands.append(d)


def _resume_step(p):
    if p.startswith(DRIVE_DIR):
        # rg-1-<percent> folders: read the real step from trainer_state.json
        try:
            with open(os.path.join(p, "trainer_state.json")) as f:
                return json.load(f).get("global_step", 0)
        except Exception:
            return -1
    return _ckpt_step(p)


if cands:
    best = max(cands, key=_resume_step)
    if _resume_step(best) > 0:
        if best.startswith(DRIVE_DIR):
            local = os.path.join(WORK_DIR, "outputs",
                                 "checkpoint-%d" % _resume_step(best))
            log("restoring Drive version %s to this machine ..." % best)
            shutil.copytree(best, local, dirs_exist_ok=True)
            best = local
        resume_from = best
        log("resuming training from %s" % resume_from)
log("starting training (2 epochs) ...")
trainer.train(resume_from_checkpoint=resume_from)
log("training done")

# ---- 4. Save adapter ------------------------------------------------------
os.makedirs(WORK_DIR + "/adapter", exist_ok=True)
model.save_pretrained(WORK_DIR + "/adapter")
tokenizer.save_pretrained(WORK_DIR + "/adapter")
log("adapter saved to %s/adapter" % WORK_DIR)
if os.path.isdir("/content/drive/MyDrive"):
    import shutil
    os.makedirs(DRIVE_DIR, exist_ok=True)
    shutil.copytree(WORK_DIR + "/adapter", DRIVE_DIR + "/adapter",
                    dirs_exist_ok=True)
    log("adapter copied to Google Drive: %s/adapter" % DRIVE_DIR)
    # All rg-1-<percent> versions stay on Drive — nothing is deleted.
else:
    log("Google Drive not mounted: adapter stays in this session only "
        "(download it from the Files panel before the runtime disconnects)")

# ---- 5. Quick test generation ---------------------------------------------
FastLanguageModel.for_inference(model)
TESTS = [
    "Build a Next.js App Router page in TypeScript that fetches a list of products from an API route and shows them in a grid with loading and error states.",
    "What is SQL injection and how do I practice it safely in my own lab?",
    "Write a React hook in TypeScript that debounces a search input value.",
]
out_lines = []
for q in TESTS:
    msgs = [{"role": "user", "content": q}]
    text = tokenizer.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to("cuda")
    out = model.generate(**inputs, max_new_tokens=512, use_cache=True)
    answer = tokenizer.batch_decode(out)[0].split("<|im_start|>assistant")[-1]
    answer = answer.replace("<|im_end|>", "").strip()
    out_lines.append("Q: %s\nA: %s\n" % (q, answer))
    log("test Q: %s" % q)
with open(WORK_DIR + "/test_outputs.txt", "w") as f:
    f.write("\n".join(out_lines))
log("test outputs saved")
if os.path.isdir("/content/drive/MyDrive"):
    import shutil
    shutil.copy(WORK_DIR + "/test_outputs.txt", DRIVE_DIR + "/test_outputs.txt")
    log("test outputs copied to Google Drive")
print("\n".join(out_lines))
log("DONE in %.1f min" % ((time.time() - START) / 60))
