# Multi-task multimodal fine-tuning & benchmarking

## What this is

This is the **fine-tuning half** of a thesis project on Bengali (Bangla) hate-speech
and meme detection. The other half — zero-shot and Chain-of-Thought (CoT) prompting
of closed- and open-source VLMs (`benchmark_cot.py`) — already exists; this folder
adds a third arm: **actually fine-tuning** an open-source Vision-Language Model
(**Qwen3-VL**, 4-bit QLoRA via **Unsloth**) on the labelled dataset, then
benchmarking it the same way, so all three approaches (zero-shot, CoT, fine-tuned)
produce directly comparable numbers.

The code runs identically on **WSL2 (Ubuntu on Windows)** and **native Ubuntu**,
and auto-adapts to the GPU it finds — tested targets are the **RTX 5090 (32 GB)**
and the **RTX Pro 6000 (96 GB)**, both Blackwell. It detects the card's VRAM at
startup and picks batch size / image resolution / sequence length to fit and keep
the GPU busy (see "One code, two GPUs" below).

> **Important — GGUF can't be fine-tuned.** The `.gguf` files you used for
> benchmarking (e.g. `Qwen3-VL-32B-Instruct-Q6_K.gguf`) are an *inference-only*
> format for llama.cpp/Ollama. QLoRA fine-tuning needs the original **safetensors**
> weights, which bitsandbytes quantizes to 4-bit at load time. This pipeline
> therefore pulls Qwen3-VL from its real HuggingFace repo, not from a GGUF file.
> Two of the models you benchmarked — **InternVL3** and **Phi-4 vision** — are
> *not* supported by Unsloth's `FastVisionModel` (different vision encoders), so
> they stay in the zero-shot/CoT track and are not fine-tuned here.

**Model input**: an image + its OCR text (Bengali). The post caption is *not*
given to the model — same as `benchmark_cot.py`.

**Model output**: a single JSON object predicting all 5 dataset labels at once:

```json
{"hate_label": "hate", "protected_categories": ["gender"],
 "attack_type": "negative_stereotypes", "meme_label": "meme",
 "meme_subcategory": "MI"}
```

Fields that don't apply are `null`/`[]` (e.g. a `non-hate` post always has
`"protected_categories": []` and `"attack_type": null`). This mirrors the JSON
schema `benchmark_cot.py` already produces.

Both training and benchmarking are **resumable** — if WSL, Windows, or the GPU
driver hiccups mid-run, just re-run the same command and it continues from
where it left off (see "Resumability" below).

## Files

There are **two training tracks** that share everything except the model loader:

- **Unsloth track** (`train.py` / `benchmark.py`) — Qwen3-VL. Fast, low-VRAM.
- **HuggingFace + PEFT track** (`train_hf.py` / `benchmark_hf.py`) — InternVL3 and
  Phi-4-multimodal, which Unsloth can't load. Same prompt, same gold labels, same
  prediction format, same metrics — so all models land in one comparable table.

| File                                           | Role                                                                                                      |
| ---------------------------------------------- | --------------------------------------------------------------------------------------------------------- |
| `config.py`                                  | Paths, model registry, hyperparameters — the single place to tune things. Most knobs also read env vars. |
| `hardware.py`                                | Detects the GPU's VRAM and auto-tunes batch/image/seq to fit (32 GB vs 96 GB).                            |
| `utils.py`                                   | Label definitions, the shared prompt, gold-label builder, robust JSON parser/normaliser.                  |
| `common.py`                                  | Shared bits used by both tracks (time-limit callback, image loader, resume helper).                       |
| `prepare_data.py`                            | Builds a stratified 70/10/20 train/val/test split →`outputs/splits/*.parquet`.                         |
| `train.py` / `benchmark.py`                | **Unsloth track** (Qwen3-VL): QLoRA fine-tune + benchmark. Resumable.                               |
| `hf_models.py`                               | Per-architecture handlers (InternVL3, Phi-4-MM): load / batch-build / generate.                           |
| `train_hf.py` / `benchmark_hf.py`          | **HF+PEFT track**: QLoRA fine-tune + benchmark for the above. Resumable.                            |
| `requirements.txt` / `requirements_hf.txt` | Deps for each track (use separate venvs).                                                                 |

## Choosing the model per machine

Pick the model with the `MTL_MODEL` environment variable (no code edit):

| `MTL_MODEL`                | Repo (real safetensors, not GGUF)                   | Best on                   |
| ---------------------------- | --------------------------------------------------- | ------------------------- |
| `qwen3vl-8b` *(default)* | `unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit`   | RTX 5090 (32 GB)          |
| `qwen3vl-32b`              | `unsloth/Qwen3-VL-32B-Instruct-unsloth-bnb-4bit`  | RTX Pro 6000 (96 GB)      |
| `qwen3vl-4b`               | `unsloth/Qwen3-VL-4B-Instruct-unsloth-bnb-4bit`   | anything / fast iteration |
| `qwen25vl-7b`              | `unsloth/Qwen2.5-VL-7B-Instruct-unsloth-bnb-4bit` | architecture comparison   |

```bash
export MTL_MODEL=qwen3vl-8b     # on the 32 GB RTX 5090 machine
export MTL_MODEL=qwen3vl-32b    # on the 96 GB RTX Pro 6000 machine
```

You can also pass any raw HuggingFace repo id as `MTL_MODEL` (it's used verbatim).
Verify exact repo names on huggingface.co/unsloth before the first run — tags
change as new checkpoints are published. **32B on the 32 GB card is very tight**
for a VLM and may OOM; the code warns you and you should prefer `qwen3vl-8b` there.

## One code, two GPUs (and two OSes)

You don't configure the GPU by hand. At startup `hardware.py` reads the card's
VRAM and sets the training knobs for you (effective batch is held ≈16 across
cards so only throughput changes, not learning dynamics):

| GPU          | VRAM  | `qwen3vl-8b` picks           | `qwen3vl-32b` picks                          | `internvl3-14b` picks (HF track)                                                                         |
| ------------ | ----- | ------------------------------ | ---------------------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| RTX 5090     | 32 GB | batch 2 × accum 8, image 1024 | batch 1 × accum 16, image 512*(tight, warns)* | batch 1 × accum 16, image 896,**tiles capped at 4** *(tightest fit in the pipeline — see below)* |
| RTX Pro 6000 | 96 GB | batch 8 × accum 2, image 1280 | batch 4 × accum 4, image 1024                 | batch 6 × accum 3, image 1152, tiles 12                                                                   |

Override any single knob with an env var when you want manual control:
`MTL_BATCH`, `MTL_ACCUM`, `MTL_IMAGE_SIDE`, `MTL_SEQ_LEN`, `MTL_IMAGE_TILES`,
`MTL_WORKERS`; or set `MTL_AUTOTUNE=0` to disable auto-tuning entirely and use
the `config.py` defaults. The chosen settings are saved to
`outputs/train_config.json` (`train_config_<model_key>.json` for HF-track
models) so benchmarking evaluates at the **same** resolution the model trained
at, even if you benchmark on the other machine.

**InternVL3-14B on the RTX 5090 is the tightest combination in this pipeline**
— it's a 14B model going through the HF+PEFT track (no Unsloth memory kernels)
on the smaller card. `MTL_IMAGE_TILES` is the lever specific to InternVL: it
splits each image into up to 12 tiles (~256 vision tokens each) based on
aspect ratio, independent of `MTL_IMAGE_SIDE` — so a wide/complex image can
still produce a much longer sequence than the resolution setting alone
suggests. Autotune caps this at 4 tiles on 32 GB. Run
`MTL_MODEL=internvl3-14b python -m mtl_finetune.train_hf --smoke-test` before
committing to a full run, and if you still OOM, lower `MTL_IMAGE_TILES` further
(e.g. `export MTL_IMAGE_TILES=2`) before touching batch size.

Nothing in the code is OS-specific — it's the same Python on **WSL2 Ubuntu** and
**native Ubuntu**. The only difference is setup/paths, covered next. On native
Ubuntu you can skip the WSL-specific storage steps and just point
`MTL_DATASET_DIR` at wherever the dataset lives on a fast local disk.

## Storage layout (WSL2 only): dataset on C:, WSL2 working files on D:

*(Native-Ubuntu users: skip this section — just keep the dataset on a local
SSD/NVMe and `export MTL_DATASET_DIR=/path/to/dataset`.)*

Your WSL2 setup: the dataset (`dataset.csv` + `images/`) will stay on the
Windows **C:** drive, while WSL2 and this project's working files (Python
environment, model cache, checkpoints) live on the **D:** drive. Two things to
get right here, because getting them wrong silently costs you hours of wall-clock
time during training (which matters — see "Training time budget" below):

1. **The WSL2 distro itself should be moved to D:.** By default, `wsl --install`
   puts the Ubuntu virtual disk (`ext4.vhdx`) under
   `C:\Users\<you>\AppData\Local\Packages\...`, on the C: drive, regardless of
   which drive you *think* you're using. Move it explicitly:

   ```powershell
   # in Windows PowerShell (as Administrator)
   wsl --shutdown
   wsl --manage Ubuntu --move D:\WSL\Ubuntu
   ```

   (Use whatever distro name `wsl -l -v` shows, e.g. `Ubuntu-22.04`.) After this,
   everything created *inside* WSL's own Linux filesystem (`/home/...`) — your
   Python venv, the pip package cache, the HuggingFace model cache, training
   checkpoints — physically lives on D:.
2. **Copy the dataset into WSL's native filesystem — don't train directly off
   `/mnt/c/...`.** Windows drives are reachable from inside WSL2 at `/mnt/c/`
   and `/mnt/d/`, but reading files there goes through a translation layer
   (9p/Plan-9) that is dramatically slower than WSL2's own ext4 disk —
   often 5-20x for many-small-file workloads like 5,108 JPEGs read every
   epoch. Copy the ~1.1 GB dataset in once:

   ```bash
   # from inside WSL2
   mkdir -p ~/data/banglahatememe
   cp -r "/mnt/c/path/to/your/dataset/dataset.csv" ~/data/banglahatememe/
   cp -r "/mnt/c/path/to/your/dataset/images"            ~/data/banglahatememe/
   ```

   Then point the pipeline at that copy instead of editing any code — every
   script reads `MTL_DATASET_DIR` (falls back to this folder's own location if
   unset):

   ```bash
   export MTL_DATASET_DIR=~/data/banglahatememe
   # optional: also relocate outputs/checkpoints explicitly (defaults to
   # mtl_finetune/outputs next to the code, which is already on D: once the
   # distro itself has been moved there per step 1)
   export MTL_OUTPUT_DIR=~/data/banglahatememe_outputs
   ```

   Add both `export` lines to `~/.bashrc` so they're set automatically in every
   new WSL shell — otherwise `config.py` silently falls back to the dataset
   bundled in this project folder.

Quick sanity check before you run anything:

```bash
df -h ~/data/banglahatememe          # should NOT show a 9p/drvfs filesystem
mount | grep "$(df --output=target ~/data/banglahatememe | tail -1)"
```

## Setup (Blackwell: RTX 5090 & RTX Pro 6000)

Both cards are Blackwell (`sm_120`) — they **require a CUDA 12.8+ PyTorch build**.
An older/stable Torch wheel will install fine and then fail at the first CUDA
kernel launch with `no kernel image is available for execution on the device`.
Identical steps on WSL2 Ubuntu and native Ubuntu.

```bash
# in your project folder (WSL2: on the D:-backed WSL home, NOT /mnt/c or /mnt/d)
cd ~/banglahatememe/mtl_finetune
python3 -m venv .venv
source .venv/bin/activate

# 1) PyTorch with CUDA 12.8 (Blackwell) FIRST — before anything else
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2) everything else
pip install -r requirements.txt

# sanity check: must print True and your card (RTX 5090 or RTX Pro 6000)
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If a machine happens to have both cards visible, this pipeline still uses a
single GPU (`cuda:0`); pick which one with `export CUDA_VISIBLE_DEVICES=0` (or `1`).

If step 1 is skipped or an incompatible Torch build gets pulled in as a
dependency of something else later, reinstall it last to force the correct
build:

```bash
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

## Run

```bash
cd ~/banglahatememe/mtl_finetune   # always run as a module from the project root
source .venv/bin/activate
export MTL_DATASET_DIR=~/data/banglahatememe   # if you followed the storage layout above

# 1) build the stratified train/val/test split (fast, CPU only, ~seconds)
python -m mtl_finetune.prepare_data

# 2) (optional) zero-shot baseline of the BASE model over the whole dataset —
#    directly comparable to your existing zero-shot/CoT numbers
python -m mtl_finetune.benchmark --mode base --split all

# 3) fine-tune (resumable — see below; run a smoke test first, see "Training
#    time budget")
python -m mtl_finetune.train

# 4) benchmark the fine-tuned model on the held-out test split
python -m mtl_finetune.benchmark --mode finetuned --split test
```

`--split` options for benchmarking: `test` (held-out split, default — use for a
fair base-vs-finetuned comparison), `val`, or `all` (whole dataset — use to
reproduce zero-shot/CoT numbers, which were computed over all 5,108 rows).

Results land in `mtl_finetune/outputs/` (or `$MTL_OUTPUT_DIR` if set):

- `metrics_<mode>.txt` — report in the **same layout as the existing CoT/zero-shot
  files** (`metrics_cot_*.txt`), for direct comparison.
- `metrics_<mode>.json` — the same numbers, machine-readable.
- `predictions_<mode>.jsonl` — per-example gold vs predicted vs raw model output.

## Training time budget

**Target: comfortably under 15 hours.** The effective batch is ≈16 on both cards,
so over the ~3,576-row train split that's **224 optimizer steps/epoch → 672 steps
for 3 epochs**. With 4-bit QLoRA + gradient checkpointing + vision layers frozen
(only the language-model attention/MLP layers train — `finetune_vision_layers: False`, since the task is Bengali-text-driven), each optimizer step is expected to
take a few seconds, putting the full 3-epoch run at a rough **4-9 hour** estimate
on the RTX 5090 (8B) and faster on the RTX Pro 6000 (bigger batch, more VRAM
headroom). 32B on the 96 GB card is heavier per step but still within budget.

This is an estimate, not a measurement: Blackwell (`sm_120`) is a brand-new
architecture, so kernel maturity in PyTorch/bitsandbytes/Triton can vary, and the
per-step cost depends on the model you pick. Two safeguards are built in:

1. **Measure before committing.** Run a short timed smoke test first:

   ```bash
   python -m mtl_finetune.train --smoke-test
   ```

   This runs 20 optimizer steps, then prints your actual measured seconds/step
   and extrapolates the full-run time, e.g.:

   ```
   [train] smoke test done — extrapolate: 672 steps * 3.10s/step ≈ 0.58h for the full 3.0-epoch run
   ```

   If the extrapolation comes out too close to 15h, drop `MTL_IMAGE_SIDE`
   (e.g. `export MTL_IMAGE_SIDE=768`) or lower `num_train_epochs` in `config.py`,
   and re-check with another `--smoke-test` run.
2. **Hard wall-clock cap.** `config.py`'s `max_train_hours` (default **12.0**)
   is enforced by a training callback: if a real run somehow runs long, it stops
   cleanly and saves a checkpoint at the cap instead of running unbounded. Since
   training is resumable, you can just re-run `python -m mtl_finetune.train`
   afterwards to finish the remaining steps in a second session. Set it to `0`
   to disable the cap entirely.

## Resumability

- **Training**: checkpoints are written every `save_steps` (default 100) to
  `outputs/checkpoints`. Re-running `python -m mtl_finetune.train` auto-detects
  the latest checkpoint and restores optimizer state, LR schedule, and step
  count. Use `--no-resume` to start fresh but keep old checkpoints, or `--fresh`
  to delete them first.
- **Benchmarking**: every prediction is appended to `predictions_<mode>.jsonl`
  and flushed immediately. Re-running skips images already in that file.
  Metrics are always recomputed from the *entire* file, so a run interrupted
  partway through and then resumed produces identical numbers to an
  uninterrupted run. `--metrics-only` recomputes metrics without doing any new
  inference (useful after manually editing/inspecting the predictions file).

## Second track: InternVL3-14B & Phi-4-multimodal (HuggingFace + PEFT)

Unsloth can't load these two architectures, so they train through plain
`transformers` + `peft` instead — but reuse the same prompt, gold labels, JSON
parser, prediction format and metrics, so their results drop straight into the
same comparison table.

**Use a separate virtualenv.** The transformers version these need can conflict
with the Unsloth stack (see version note below).

```bash
# separate env for this track
python3 -m venv .venv-hf && source .venv-hf/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements_hf.txt

# splits are shared — only build them once (either env is fine)
python -m mtl_finetune.prepare_data

# --- InternVL3-14B ---
MTL_MODEL=internvl3-14b python -m mtl_finetune.benchmark_hf --mode base --split all   # zero-shot baseline
MTL_MODEL=internvl3-14b python -m mtl_finetune.train_hf --smoke-test                  # time it first
MTL_MODEL=internvl3-14b python -m mtl_finetune.train_hf                               # full run (resumable)
MTL_MODEL=internvl3-14b python -m mtl_finetune.benchmark_hf --mode finetuned --split test

# --- Phi-4-multimodal ---
MTL_MODEL=phi4-mm python -m mtl_finetune.train_hf --smoke-test
MTL_MODEL=phi4-mm python -m mtl_finetune.train_hf
MTL_MODEL=phi4-mm python -m mtl_finetune.benchmark_hf --mode finetuned --split test
```

Outputs are namespaced by model so nothing overwrites the Qwen results:
`predictions_<model_key>_<mode>.jsonl`, `metrics_<model_key>_<mode>.{txt,json}`,
adapter in `outputs/adapter_<model_key>/`.

**This track is more fragile than the Unsloth one** — both models use
`trust_remote_code` and are sensitive to library versions. Always run
`--smoke-test` (and `benchmark_hf ... --limit 8`) first; if something mismatches
your installed model revision it will surface there, localised to `hf_models.py`.
What each does:

- **InternVL3-14B** → transformers-native `-hf` repo, 4-bit QLoRA on the language
  layers (vision frozen), standard messages/chat-template API.
- **Phi-4-multimodal** → loaded via `trust_remote_code`; trains the model's
  **built-in vision LoRA** (per Microsoft's `sample_finetune_vision.py`) in bf16.
  Despite the "reasoning-vision-15B" nickname this is the ~5.6B `Phi-4-multimodal- instruct` — the only Phi-4 with an image encoder (`Phi-4-reasoning` is text-only
  and can't be trained on images).

### Version conflicts (important)

- **InternVL3-hf** needs `transformers>=4.52`.
- **Phi-4-multimodal**'s remote code historically pinned an **older** transformers
  (~4.48.x). If Phi-4 errors on model import in the shared `.venv-hf`, give it its
  **own** venv: `pip install "transformers==4.48.2"` plus the rest of
  `requirements_hf.txt`. InternVL3 and Qwen keep their own envs. This is why the
  three model families are kept in separate environments — it's the reliable way
  to get all of them running without dependency fights.

## Metrics reported per task

Matches the conventions already used in the CoT benchmark's `.txt`/`.json` files:

- **Hate** / **Meme** (binary, all usable rows): accuracy, macro-F1, weighted-F1,
  precision/recall/F1 for the positive class, confusion matrix.
- **Protected categories** (multi-label, **gold-hate rows only**): micro/macro/
  weighted/samples-F1, exact-match (subset accuracy), Hamming loss, per-class P/R/F1.
- **Attack type** (single-label, **gold-hate rows only**, 12 classes): accuracy,
  macro-F1, weighted-F1, per-class P/R/F1.
- **Meme subcategory** (single-label, **gold-meme rows only**, 5 codes: CM =
  Character Macro, FM = Format Macro, MI = Memetic Images, TS = Transferred
  Symbols, MT = Memetic Trends): accuracy, macro-F1, weighted-F1, per-class P/R/F1.

Conditional tasks (attack type, protected categories, subcategory) are scored
**only on rows whose gold parent label applies** — exactly like the CoT
reference files. Predictions with no parseable JSON are counted as
`failed/missing` and excluded from the metrics rather than scored as wrong.

Because hate is imbalanced (~12% of the dataset), **macro-F1 and F1(hate)** are
the meaningful headline numbers — not raw accuracy.

## Switching models

Use `MTL_MODEL` (see "Choosing the model per machine" above) — no code edit
needed. It accepts a registry key (`qwen3vl-8b`, `qwen3vl-32b`, `qwen3vl-4b`,
`qwen25vl-7b`) or any raw Unsloth 4-bit vision repo id. To add a permanent preset,
edit `MODEL_REGISTRY` in `config.py`.

**Not fine-tunable at all, in any track:** GGUF files (inference-only format).
InternVL3 and Phi-4-multimodal aren't supported by Unsloth's `FastVisionModel`,
but they ARE trainable via the HF+PEFT track — see "Second track" above.

## Troubleshooting

**CUDA out-of-memory, Unsloth track** (most likely with `qwen3vl-32b` on the
32 GB RTX 5090): the autotuner already picks a conservative profile, but if it
still OOMs, force knobs down via env vars (in order of impact):

1. `export MTL_IMAGE_SIDE=512` (fewer vision tokens — biggest lever).
2. `export MTL_BATCH=1` (accumulation keeps the effective batch ≈16).
3. `export MTL_SEQ_LEN=1280`.
   Or just switch to `export MTL_MODEL=qwen3vl-8b` on that card.

**CUDA out-of-memory, HF track** (most likely with `internvl3-14b` on the
32 GB RTX 5090 — the tightest combination in this pipeline, see "One code, two
GPUs" above): in order of impact:

1. `export MTL_IMAGE_TILES=2` — InternVL-specific, caps dynamic image tiling
   (the biggest lever for this model; `MTL_IMAGE_SIDE` alone does not bound it).
2. `export MTL_IMAGE_SIDE=640`.
3. Confirm `MTL_BATCH` is `1` (autotune already sets this at 32 GB).
   If it still won't fit, run InternVL3-14B on the 96 GB RTX Pro 6000 instead, or
   try `phi4-mm` (~5.6B, much lighter) on the 5090.

**`torch.cuda.is_available()` is `False` or the device name is wrong** — re-check
the CUDA 12.8 PyTorch install; on Blackwell this is almost always a stale Torch
build, not a driver problem.

**Startup prints a VRAM/GPU line** (`[hw] GPU: ... | NN GB VRAM`) — that's the
autotuner reporting what it detected and the batch/image/seq it chose. If the
detected VRAM looks wrong, the rest of the tuning will be off too.
