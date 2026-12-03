# Qwen3-4B Mixed SFT (Next.js coding + ethical hacking)

QLoRA fine-tune of `unsloth/Qwen3-4B-Instruct-2507-bnb-4bit` on 5,133 mixed ShareGPT samples:
- 1,345 ethical-hacking conversations (theprint/h4xx0r, legal-lab framing)
- 3,333 CodeAlpaca samples filtered to JavaScript/TypeScript/web
- 455 React + TypeScript frontend samples (runanlab/gpt-5.4-frontend)

2 epochs, max_seq 4096, LoRA r=16. Runs in a Kaggle notebook with GPU T4 + internet on.
`train.py` downloads the datasets from Hugging Face at runtime and saves the LoRA
adapter to `/kaggle/working/adapter` plus test generations to `/kaggle/working/test_outputs.txt`.

Local dataset check (no GPU needed): `python3 train.py --prep-only` → PREP OK: 5133 samples.
