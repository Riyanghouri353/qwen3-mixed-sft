# rg-1 — Riyan's own AI

QLoRA fine-tune of `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` on 5,147 mixed ShareGPT samples:
- 1,345 ethical-hacking conversations (theprint/h4xx0r, legal-lab framing)
- 3,333 CodeAlpaca samples filtered to JavaScript/TypeScript/web
- 455 React + TypeScript frontend samples (runanlab/gpt-5.4-frontend)
- 14 identity Q&As teaching the model its own name, **rg-1**, built by Riyan Ghouri — so it answers "rg-1" when someone asks who it is

2 epochs, max_seq 4096, LoRA r=16. Runs in Google Colab on a free T4 GPU
(`train_colab.py`); `train.py` is the Kaggle variant. The finished adapter
copies to Google Drive `MyDrive/rg-1` plus test generations to
`test_outputs.txt`.

Safety net: every 128 steps (~10% of the run) the checkpoint is copied
to `MyDrive/rg-1` as `rg-1-10`, `rg-1-20`, `rg-1-30`, and so on — and ALL
versions are kept, nothing is ever deleted. If the Colab runtime
disconnects, re-running the script resumes from the newest Drive version
instead of starting over. (For a completely fresh run from zero, delete
the `rg-1-*` folders from Drive first.)

Local dataset check (no GPU needed): `python3 train_colab.py --prep-only` → PREP OK: 5147 samples.
