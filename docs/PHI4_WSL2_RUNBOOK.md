# Running Phi-4-multimodal fine-tuning in WSL2 — Runbook

A step-by-step record of everything done to fine-tune and benchmark
**`microsoft/Phi-4-multimodal-instruct`** on the Bengali hate/meme dataset, inside
**WSL2 (Ubuntu)**, on an **RTX 5090 (32 GB)**.

This document merges two working sessions:

- the initial **environment setup** (moving the project into WSL2, venv, deps), and
- the **debugging + running** session that got Phi-4 training and evaluation to
  actually complete.

It is written so it can be followed again from scratch, or handed to someone else.

---

## 0. System context

| Thing                     | Value                                                                                   |
| ------------------------- | --------------------------------------------------------------------------------------- |
| GPU                       | NVIDIA RTX 5090, 32 GB (Blackwell,`sm_120`)                                           |
| OS                        | Windows 11 +**WSL2 Ubuntu**                                                       |
| WSL2 install location     | **Drive D** (`D:\WSL`)                                                          |
| Model track               | HuggingFace + PEFT (`train_hf.py` / `benchmark_hf.py`) — Unsloth cannot load Phi-4 |
| Python                    | 3.10 (WSL default)                                                                      |
| Key pin                   | **`transformers==4.48.2`** (the version Phi-4-MM's remote code expects)         |
| CUDA build                | PyTorch**cu128** (Blackwell needs CUDA 12.8)                                      |

Final layout **inside WSL2** after setup:

```
/home/<user>/banglahatememe/                 <- run all commands from HERE
├── .venv-phi4/                        <- dedicated Phi-4 virtualenv
└── mtl_finetune/                      <- the code package (MUST be named mtl_finetune)
    ├── config.py, utils.py, hardware.py, common.py
    ├── prepare_data.py
    ├── train_hf.py, benchmark_hf.py, hf_models.py
    ├── requirements_hf.txt
    └── outputs/                       <- splits, checkpoints, adapter, metrics
/home/<user>/data/banglahatememe/            <- dataset on WSL's fast native disk
├── dataset.csv
└── images/                            (5108 .jpg)
```

> **Golden rule for paths:** run every `python -m mtl_finetune.X` command from
> `~/banglahatememe` (the **parent** of `mtl_finetune/`), never from *inside*
> `mtl_finetune/`. The code does `from mtl_finetune import utils`, so Python must
> see a folder literally named `mtl_finetune` in the current directory.

---

## Part A — One-time environment setup

### A1. Confirm WSL2 lives on Drive D (not C)

By default `wsl --install` puts the distro's virtual disk on C:. Check:

```powershell
# Windows PowerShell
wsl -l -v
```

If the `.vhdx` is still under `C:\Users\...\AppData\Local\Packages\...`, move it to D:

```powershell
wsl --shutdown
wsl --manage Ubuntu --move D:\WSL\Ubuntu
```

(Use whatever distro name `wsl -l -v` shows.) After this, everything created
*inside* WSL (`/home/...`) — venv, model cache, checkpoints — physically lives on D:.

### A2. Copy the project + dataset into WSL's native filesystem

**Do not train off `/mnt/c/...` directly** — reading 5,108 JPEGs every epoch
through the Windows↔WSL 9p layer is 5–20× slower than WSL's own ext4 disk.

The project folder on C: (`fine_tune`) contains the package files
(`config.py`, `__init__.py`, …) **directly** — so it must be **renamed to
`mtl_finetune`** on the way in (the package name must match the folder name):

```bash
# inside WSL2 (open "Ubuntu" from Windows Terminal, or `wsl` from PowerShell)
mkdir -p ~/banglahatememe ~/data/banglahatememe

# copy + rename fine_tune -> mtl_finetune
cp -r /path/to/finetune/mtl_finetune ~/banglahatememe/mtl_finetune

# dataset (CSV + images)
cp /path/to/BanglaHateMeme-dataset/dataset.csv ~/data/banglahatememe/
cp -r /path/to/BanglaHateMeme-dataset/images        ~/data/banglahatememe/
```

Verify the shape:

```bash
ls ~/banglahatememe/mtl_finetune/config.py     # must exist
ls ~/banglahatememe/mtl_finetune/__init__.py   # must exist
ls ~/data/banglahatememe/dataset.csv     # must exist
```

Clear any stale bytecode copied from Windows (compiled under the old folder name):

```bash
find ~/banglahatememe/mtl_finetune -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
```

### A3. Create the dedicated Phi-4 virtualenv

If `python3 -m venv` complains that **ensurepip is not available**, install the
venv package first (this is a missing-system-package issue, common on fresh WSL2):

```bash
sudo apt update
sudo apt install python3.10-venv -y      # match your python3 --version if not 3.10
```

Then:

```bash
cd ~/banglahatememe
python3 -m venv .venv-phi4
source .venv-phi4/bin/activate            # prompt should now show (.venv-phi4)

pip install --upgrade pip
# 1) CUDA 12.8 PyTorch FIRST (Blackwell / RTX 5090) — before anything else
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
# 2) HF-track deps
pip install -r mtl_finetune/requirements_hf.txt
# 3) pin transformers to the version Phi-4-MM's remote code needs
pip install "transformers==4.48.2"

# sanity check: MUST print True and "NVIDIA GeForce RTX 5090"
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If that prints `False`, it's a stale Torch build — reinstall the cu128 build,
it is not a driver problem on Blackwell.

### A4. Environment variables

```bash
export MTL_DATASET_DIR=~/data/banglahatememe   # where dataset.csv + images/ live
export MTL_MODEL=phi4-mm                   # selects Phi-4-multimodal-instruct
```

Add these to `~/.bashrc` so every new shell has them:

```bash
echo 'export MTL_DATASET_DIR=~/data/banglahatememe' >> ~/.bashrc
echo 'export MTL_MODEL=phi4-mm'              >> ~/.bashrc
```

---

## Part B — Running the pipeline

Always from `~/banglahatememe` with `.venv-phi4` active.

```bash
cd ~/banglahatememe
source .venv-phi4/bin/activate
export MTL_DATASET_DIR=~/data/banglahatememe
export MTL_MODEL=phi4-mm
```

### B1. Build the train/val/test split

```bash
python -m mtl_finetune.prepare_data
```

Writes `outputs/splits/{train,val,test}.parquet` (stratified 70/10/20).

### B2. (Optional) zero-shot baseline of the untrained model

Establishes the "before" numbers for the fine-tuning gain:

```bash
python -m mtl_finetune.benchmark_hf --mode base --split test
# -> outputs/metrics_phi4-mm_base.txt
```

### B3. Smoke-test the training first (measures real seconds/step)

```bash
python -m mtl_finetune.train_hf --smoke-test
```

Runs ~20 steps and prints an extrapolated full-run time. Expect something like:

```
[hw] GPU: NVIDIA GeForce RTX 5090 | 32 GB VRAM | 1 device(s) visible
[hw] train settings: batch=2 x accum=8 (eff 16) | image_side=1024 | seq_len=2048 | image_tiles=6
[hf] Phi-4-MM: 512 trainable LoRA tensors
[hf-train] smoke test -> 669 steps * X.XXs/step ≈ Y.YYh for the full run
```

The smoke test does **not** save a final adapter. If the estimate approaches ~15h,
lower resolution: `export MTL_IMAGE_SIDE=768` and re-run the smoke test.

### B4. Full fine-tune (resumable)

```bash
python -m mtl_finetune.train_hf
```

- Checkpoints save every 100 steps to `outputs/checkpoints_phi4-mm/`.
- If it stops/crashes, **re-run the same command** — it prints
  `RESUMING from checkpoint-N` and continues.
- Add `--fresh` **only** to delete checkpoints and start completely over.
- Final adapter saved to `outputs/adapter_phi4-mm/`, plus
  `outputs/train_config_phi4-mm.json` (records the image/seq settings so eval
  matches training).

### B5. Benchmark the fine-tuned model

Sanity-check 8 rows first, then the full test split:

```bash
python -m mtl_finetune.benchmark_hf --mode finetuned --split test --limit 8
python -m mtl_finetune.benchmark_hf --mode finetuned --split test
```

Outputs (namespaced by model so nothing collides):

- `outputs/metrics_phi4-mm_finetuned.txt`  — report, same layout as the CoT files
- `outputs/metrics_phi4-mm_finetuned.json` — machine-readable
- `outputs/predictions_phi4-mm_finetuned.jsonl` — per-example gold vs predicted

Benchmarking is also resumable (skips images already in the jsonl). Delete the
jsonl to force a clean re-run.

---

## Part C — Troubleshooting log (bugs hit, and the fixes)

Every issue below was actually encountered and fixed while getting Phi-4 to run.
Fixes were applied **in place** on the WSL2 copy (see "Editing files in place" note
at the end — full-file copies from Windows kept silently not landing).

### C1. `prepare_data` → `KeyError: 'Final_Hate_Label'`

**Cause:** the code's column constants in `utils.py` were `Final_`-prefixed
(`Final_Hate_Label`, `OCR TEXT`, …), but the actual dataset CSV uses the
**unprefixed** names (`Hate Label`, `OCR Text`, `Protected Categories`,
`Attack Type`, `Meme Label`, `Meme Subcategory`) — the same convention as
`benchmark_cot.py`.
**Fix (the chosen resolution):** edit `utils.py` so the `COL_*` constants match
the real CSV:

```python
COL_CONTENT   = "Content"
COL_IMAGE     = "Image Path"
COL_OCR       = "OCR Text"
COL_HATE      = "Hate Label"
COL_PROTECTED = "Protected Categories"
COL_ATTACK    = "Attack Type"
COL_MEME      = "Meme Label"
COL_SUBCAT    = "Meme Subcategory"
```

> Check your CSV's header any time this recurs: `head -1 ~/data/banglahatememe/dataset.csv`
> and make the `COL_*` constants match it exactly. (An alternative is to supply a
> CSV whose columns match the code — but editing the 8 constants is simpler.)

### C2. Training → `RuntimeError: Sizes of tensors must match except in dimension 0. Expected size 7 but got size 5`

**Cause:** Phi-4-MM's HD-transform crops each image into a **variable number of
tiles** based on aspect ratio (5 vs 7). The collate did a plain
`torch.cat(img_embeds, dim=0)`, which can't stack mismatched crop counts.
**Fix:** in `hf_models.py`, add a `_cat_with_pad()` helper (pads the crop
dimension to the batch max, then concatenates; `image_attention_mask` padded the
same way so padded crops are ignored) — this is exactly what Microsoft's official
`sample_finetune_vision.py` collator does. Use it for `input_image_embeds` and
`image_attention_mask`. Works at any batch size.

### C3. `benchmark_hf` → `ModuleNotFoundError: No module named 'unsloth'`

**Cause:** `benchmark_hf.py` reuses metric functions from `benchmark.py`, but
`benchmark.py` imported `unsloth` at the top — and `unsloth` isn't installed in
`.venv-phi4` (correctly — it's the Unsloth track's dep).
**Fix:** make the unsloth import **lazy** — move `from unsloth import FastVisionModel`
from the top of `benchmark.py` into the `load_model()` function that actually uses it.

### C4. Eval → `Phi4MMAudioFeatureExtractor.__init__() missing 3 required positional arguments`

**Cause:** `load_infer` loaded the processor from the **saved adapter dir**, but
Phi-4-MM's audio feature-extractor config doesn't round-trip through
`save_pretrained` (drops `audio_compression_rate` / `audio_downsample_rate` /
`audio_feat_stride`).
**Fix:** load the **processor from the base repo** (`cfg.model_name`), not the
adapter dir — the processor is unchanged by training. The **model** still loads
your trained weights from the adapter dir.

```python
# in Phi4MMHandler.load_infer:
processor = AutoProcessor.from_pretrained(cfg.model_name, trust_remote_code=True, num_crops=cfg.max_image_tiles)
model     = AutoModelForCausalLM.from_pretrained(adapter_dir, ...)   # <- stays adapter_dir
```

### C5. Benchmark ran but **all predictions failed** → `gen_error: KeyError: 'OCR Text'`

**Cause:** `run_inference` iterated rows with `df.itertuples()`, which **renames
columns containing spaces** (`"OCR Text"` → `_6`) because namedtuple fields can't
have spaces. So `row["OCR Text"]` raised `KeyError`.
**Fix:** iterate with `df.to_dict("records")` (preserves original column names) in
both `benchmark_hf.py` and `benchmark.py`; drop the now-unneeded `row = row._asdict()`.

### C6. Full run "resumed" from the smoke-test checkpoint

**Symptom:** the full run printed `RESUMING from checkpoint-20` (the 20-step smoke
checkpoint) instead of starting clean.
**Fix:** start the real run with `--fresh` (deletes old checkpoints), so it trains
a clean 3-epoch schedule from step 0. Note: the trainer reports **669** steps for
3 epochs (223 steps/epoch × 3), which is correct — an earlier "672" was a
rounding-up estimate, not a resume artifact.

### C7. Training run got **stuck / frozen**

**Fix:** kill it and resume.

```bash
# Ctrl+C in the stuck terminal, or:
pkill -f mtl_finetune.train_hf
nvidia-smi                       # confirm the GPU is free; kill -9 <PID> if not
python -m mtl_finetune.train_hf  # resumes from the last checkpoint (no --fresh)
```

If it hangs again at the same spot (DataLoader worker deadlock), disable workers:

```bash
MTL_WORKERS=0 python -m mtl_finetune.train_hf
```

---

## Part D — Improving results: hate-class oversampling

**Problem observed:** the fine-tuned model detects hate poorly — `recall_hate ≈ 0.12`
(only 14 of 120 hate examples flagged), because hate is ~12% of the data and the
model defaults to "non-hate". Protected-categories and attack-type then cascade to
near-zero (they only apply to hate rows).

**Fix:** oversample the hate rows in the **train split only** so the model sees them
more often. Controlled by `MTL_HATE_OVERSAMPLE` (added to `prepare_data.py`):

```bash
# rebuild splits with 4x hate oversampling (hate goes ~12% -> ~35% of train).
# test/val are IDENTICAL to before (same seed; only train changes) -> fair comparison.
MTL_HATE_OVERSAMPLE=4 python -m mtl_finetune.prepare_data

# retrain from scratch on the rebalanced data
python -m mtl_finetune.train_hf --fresh

# re-benchmark on the (unchanged) test split
rm -f mtl_finetune/outputs/predictions_phi4-mm_finetuned.jsonl
rm -f mtl_finetune/outputs/metrics_phi4-mm_finetuned.*
python -m mtl_finetune.benchmark_hf --mode finetuned --split test
```

Watch `recall_hate` and `macro_f1` in the new report. Trade-off: too much
oversampling raises recall but can hurt precision (model over-predicts "hate") —
tune the factor (3 / 4 / 5) from the numbers. `MTL_HATE_OVERSAMPLE` only matters
for `prepare_data` (that's where splits are built).

---

## Part E — Results so far (Phi-4-multimodal, no oversampling)

Held-out test split, 1022 rows, **100% valid-JSON output**:

| Task                 | Metric                 | Value                                              |
| -------------------- | ---------------------- | -------------------------------------------------- |
| Hate label           | macro-F1 / recall_hate | 0.562 /**0.117** (weak — imbalance)         |
| Meme label           | macro-F1               | **0.842** (strong; beats the CoT-32B ≈0.71) |
| Meme subcategory     | acc / macro-F1         | 0.457 / 0.334                                      |
| Protected categories | micro-F1               | 0.145 (cascades from hate)                         |
| Attack type          | acc                    | 0.050 (cascades from hate)                         |

Takeaway: meme detection is genuinely strong; hate detection is the weak point and
is what the oversampling experiment (Part D) targets. The `--mode base` (untrained)
numbers were poor — which is the expected, desired evidence that fine-tuning helped.

---

## Part F — Saving results back to Windows

From WSL, Windows drives are under `/mnt/`:

```bash
DEST="/path/to/results"
mkdir -p "$DEST"
cp ~/banglahatememe/mtl_finetune/outputs/metrics_phi4-mm_*.txt      "$DEST"/
cp ~/banglahatememe/mtl_finetune/outputs/metrics_phi4-mm_*.json     "$DEST"/
cp ~/banglahatememe/mtl_finetune/outputs/predictions_phi4-mm_*.jsonl "$DEST"/
```

Or browse WSL files from Windows Explorer directly:
`\\wsl$\Ubuntu\home\<user>\banglahatememe\mtl_finetune\outputs`

**Rename per experiment** so runs don't overwrite each other, e.g. copy the
no-oversampling report as `metrics_phi4-mm_finetuned_ovs1.txt` before re-training
with oversampling.

---

## Key lessons / gotchas

- **Run from `~/banglahatememe`, not inside `mtl_finetune/`** (package-import requirement).
- **The package folder must be named `mtl_finetune`** (rename `fine_tune` on copy).
- **Copy the dataset onto WSL's native disk**, never train off `/mnt/c/...`.
- **`transformers==4.48.2`** for Phi-4-MM; **cu128 PyTorch** for the RTX 5090.
- **CSV columns are unprefixed** (`Hate Label`, `OCR Text`, …) — the code was
  aligned to that; verify with `head -1 dataset.csv` if `KeyError` recurs.
- **Editing files in place beats copying whole files.** Full-file copies from
  Windows repeatedly failed to land silently (line numbers in tracebacks stayed
  frozen). Small in-place edits — or `python3 - <<'PYEOF' … PYEOF` patch scripts
  that self-verify with `grep` — were reliable. After any edit:
  `find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null`.
- **Everything is resumable** (train: last checkpoint; benchmark: skips done rows).
- **Both cards / OSes:** the same code auto-tunes to the GPU's VRAM; no manual
  batch-size config needed.
