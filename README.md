# BanglaHateMeme: code

Code for **"BanglaHateMeme: A Multimodal Benchmark for Fine-Grained Hate Speech Detection in Bangla Memes"** (submitted to *Array*, Elsevier).

The dataset (5,108 Bangla memes and posts, five annotation tasks) is released separately: **`<DATASET_URL>`**. Model outputs and analysis results (predictions, metrics, traces, fusion cross-validation results) are in **`<RESULTS_URL>`**.

> **Content warning.** The dataset and the prompts in this repository contain hateful and offensive material in Bangla, including slurs and content attacking people for their gender, religion, ethnicity, nationality and disability.

## Repository layout

| Folder | What it does | Paper section |
|---|---|---|
| `fusion/` | BanglaBERT + ViT fusion baseline (concat fusion, focal loss), single split or K-fold CV, plots | Fusion model results |
| `vlm_prompting/` | Zero-shot and multi-turn chain-of-thought benchmarks for vision-language models through an OpenAI-compatible server, llama.cpp, Gemini, Anthropic or Phi-4-MM | VLM benchmark |
| `finetune/` | QLoRA fine-tuning and evaluation: Unsloth track (Qwen3-VL) and Hugging Face + PEFT track (InternVL3, Phi-4-MM) | Fine-tuned VLMs |
| `docs/` | Step-by-step runbook for the Phi-4-MM fine-tuning run on WSL2 | Reproduction notes |

## Data setup

Download the dataset and place it so the folder contains `dataset.csv` and `images/`:

```
data/
├── dataset.csv
└── images/
```

CSV columns used by the code: `Image Path`, `OCR Text`, `Hate Label`, `Protected Categories`, `Attack Type`, `Meme Label`, `Meme Subcategory`.

## 1. Fusion baseline

```bash
cd fusion
pip install -r requirements.txt
python src/check_env.py                       # optional: sanity-check GPU and data paths
python src/train.py --csv_path ../data/dataset.csv --img_dir ../data \
    --fusion concat --loss focal --amp --output_dir checkpoints      # single split (default --folds 1)
python src/evaluate.py --csv_path ../data/dataset.csv --img_dir ../data \
    --checkpoint_path checkpoints/best_model.pth --results_dir results
```

All hyperparameters are command-line flags (`python src/train.py --help`). The default seed is 42. Add `--folds 5` for stratified 5-fold cross-validation; it writes `best_model_fold<k>.pth` and `cv_results.csv`, and `--resume` continues an interrupted run.

## 2. VLM prompting (zero-shot and chain-of-thought)

Settings are read from environment variables (names start with `BENCH_`).

```bash
cd vlm_prompting
pip install -r requirements.txt

# Example: a local OpenAI-compatible server (llama.cpp server, Ollama, vLLM)
export BENCH_PROVIDER=openai
export BENCH_OPENAI_BASE_URL=http://localhost:8080/v1
export BENCH_OPENAI_MODEL=<model name served>
export BENCH_DATASET_DIR=../data
export BENCH_OUT_DIR=results_zeroshot
python benchmark_zeroshot.py

export BENCH_OUT_DIR=results_cot
python benchmark_cot.py
```

Runs are resumable: finished images are skipped when you re-run. API keys are read from environment variables (`OPENAI_API_KEY`, `GEMINI_API_KEY` or `GOOGLE_API_KEY`, `ANTHROPIC_API_KEY`) and never stored in the code.

## 3. Fine-tuning (QLoRA)

Run every command from `finetune/` (the folder that contains `mtl_finetune/`).

```bash
cd finetune
export MTL_DATASET_DIR=../data
export MTL_OUTPUT_DIR=./outputs

# Unsloth track (Qwen3-VL)
pip install -r requirements_unsloth.txt     # install a CUDA 12.8 PyTorch first, see mtl_finetune/README.md
export MTL_MODEL=qwen3vl-32b
python -m mtl_finetune.prepare_data         # stratified 70/10/20 split
python -m mtl_finetune.train
python -m mtl_finetune.benchmark --mode finetuned --split test

# Hugging Face + PEFT track (InternVL3, Phi-4-MM): use a separate virtual environment
pip install -r requirements_hf.txt
export MTL_MODEL=internvl3-14b              # or phi4-mm
python -m mtl_finetune.train_hf
python -m mtl_finetune.benchmark_hf --mode finetuned --split test
```

More detail, including GPU auto-tuning and resuming, is in `finetune/mtl_finetune/README.md` and `docs/PHI4_WSL2_RUNBOOK.md`.

## Results

Predictions, metrics and chain-of-thought traces for every run in the paper are in the separate results release (`<RESULTS_URL>`). Each metric in the paper can be recomputed from the prediction files and the dataset labels.

## Notes on reproduction

- Zero-shot and CoT metrics are computed over all 5,108 items. Fine-tuned metrics are computed on the 1,022-item held-out test partition of the 70/10/20 split.
- The prompted Phi-4 runs in the paper used Phi-4-reasoning-vision-15B. The fine-tuning code uses Phi-4-multimodal-instruct (5.6B).
- Exact numbers can differ slightly across hardware, library versions and quantization formats (the open-weight runs in the paper used GGUF quantizations through llama.cpp).

## Licence

Code: MIT (see `LICENSE`). The dataset has its own licence (CC BY-NC-SA 4.0) and is distributed separately.

## Citation

See `CITATION.cff`. A BibTeX entry will be added when the paper is published.
