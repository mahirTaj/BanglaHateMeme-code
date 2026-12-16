"""
Second training track — QLoRA fine-tuning for InternVL3 / Phi-4-multimodal via
HuggingFace Transformers + PEFT (models Unsloth can't load).

Select the model with MTL_MODEL, then run exactly like the Unsloth track:
    MTL_MODEL=internvl3-14b python -m mtl_finetune.train_hf
    MTL_MODEL=phi4-mm        python -m mtl_finetune.train_hf

Same behaviour as train.py: VRAM autotune, resumable (--no-resume / --fresh),
wall-clock cap (CFG.max_train_hours), and --smoke-test to measure seconds/step
first. The model-specific bits (loading, batch building, generation) live in
hf_models.py; everything else — the prompt, gold labels, resumability — is
shared with the Unsloth track so results stay comparable.

Use a SEPARATE virtualenv from the Unsloth track (see requirements_hf.txt): the
transformers version InternVL3-hf / Phi-4 need can conflict with the Unsloth
stack.
"""

import argparse
import json
import os
import shutil

import pandas as pd
import torch
from datasets import Dataset
from transformers import Trainer, TrainingArguments

from mtl_finetune.config import CFG
from mtl_finetune import utils
from mtl_finetune.common import TimeLimitCallback, load_image, resolve_resume_checkpoint
from mtl_finetune.hardware import apply_autotune, get_gpu_info
from mtl_finetune.hf_models import get_handler


def make_dataset(parquet_path: str) -> Dataset:
    """Rows are kept light: image is loaded lazily per-batch by the collator."""
    df = pd.read_parquet(parquet_path)
    return Dataset.from_pandas(
        df[["abs_image_path", utils.COL_OCR, "target_text"]], preserve_index=False)


def make_collode(handler, processor):
    def _collate(rows):
        examples = [{
            "image": load_image(r["abs_image_path"], CFG.max_image_side),
            "ocr": r[utils.COL_OCR],
            "target": r["target_text"],
        } for r in rows]
        return handler.collate(examples, processor, CFG)
    return _collate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after N steps (overrides epochs); use ~20 to time a smoke test")
    ap.add_argument("--smoke-test", action="store_true",
                    help="shortcut for --max-steps 20 --no-resume")
    args = ap.parse_args()
    if args.smoke_test and not args.max_steps:
        args.max_steps = 20
        args.no_resume = True

    if CFG.model_track != "hf":
        raise SystemExit(
            f"MTL_MODEL={CFG.model_key} is a '{CFG.model_track}' model. "
            f"Use `python -m mtl_finetune.train` for Qwen3-VL, or set "
            f"MTL_MODEL=internvl3-14b / phi4-mm for this HF track.")

    eff = apply_autotune(CFG, role="train")
    handler = get_handler(CFG)

    ckpt_dir = os.path.join(CFG.output_dir, f"checkpoints_{CFG.model_key}")
    if args.fresh and os.path.isdir(ckpt_dir):
        print(f"[hf-train] --fresh: removing {ckpt_dir}")
        shutil.rmtree(ckpt_dir)

    print(f"[hf-train] loading {CFG.model_name} via handler '{CFG.model_handler}'")
    model, processor = handler.load_train(CFG)

    train_ds = make_dataset(os.path.join(CFG.splits_dir, "train.parquet"))
    print(f"[hf-train] train examples: {len(train_ds)}")

    steps_per_epoch = -(-len(train_ds) // (
        CFG.per_device_train_batch_size * CFG.gradient_accumulation_steps))
    full_run_steps = round(steps_per_epoch * CFG.num_train_epochs)
    print(f"[hf-train] ~{steps_per_epoch} steps/epoch -> "
          f"{args.max_steps or full_run_steps} steps")

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    callbacks = []
    if CFG.max_train_hours and not args.max_steps:
        callbacks.append(TimeLimitCallback(CFG.max_train_hours * 3600))

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            per_device_train_batch_size=CFG.per_device_train_batch_size,
            gradient_accumulation_steps=CFG.gradient_accumulation_steps,
            num_train_epochs=CFG.num_train_epochs,
            max_steps=args.max_steps if args.max_steps else -1,
            learning_rate=CFG.learning_rate,
            warmup_ratio=CFG.warmup_ratio,
            weight_decay=CFG.weight_decay,
            lr_scheduler_type=CFG.lr_scheduler_type,
            logging_steps=CFG.logging_steps,
            save_strategy="steps",
            save_steps=CFG.save_steps,
            save_total_limit=CFG.save_total_limit,
            optim="adamw_torch",
            bf16=bf16, fp16=not bf16,
            gradient_checkpointing=True,
            seed=CFG.seed,
            output_dir=ckpt_dir,
            report_to="none",
            remove_unused_columns=False,   # our collator needs the raw columns
            dataloader_num_workers=CFG.dataloader_num_workers,
            dataloader_pin_memory=True,
        ),
        train_dataset=train_ds,
        data_collator=make_collode(handler, processor),
        callbacks=callbacks,
    )

    resume_ckpt = resolve_resume_checkpoint(ckpt_dir, CFG.resume, args.no_resume)
    print(f"[hf-train] {'RESUMING from ' + resume_ckpt if resume_ckpt else 'fresh run'}")
    stats = trainer.train(resume_from_checkpoint=resume_ckpt)

    runtime_s = stats.metrics.get("train_runtime", 0)
    print(f"[hf-train] elapsed {runtime_s/3600:.2f}h | metrics {stats.metrics}")
    if args.max_steps:
        sps = runtime_s / max(args.max_steps, 1)
        print(f"[hf-train] smoke test -> {full_run_steps} steps * {sps:.2f}s/step "
              f"≈ {full_run_steps*sps/3600:.2f}h for the full run")

    adapter_dir = os.path.join(CFG.output_dir, f"adapter_{CFG.model_key}")
    if args.smoke_test:
        print(f"[hf-train] --smoke-test: not saving a final adapter to {adapter_dir}")
    else:
        print(f"[hf-train] saving -> {adapter_dir}")
        handler.save(model, processor, adapter_dir)
        eff["adapter_dir"] = adapter_dir
        with open(os.path.join(CFG.output_dir, f"train_config_{CFG.model_key}.json"), "w") as f:
            json.dump(eff, f, indent=2)
    print("[hf-train] done")


if __name__ == "__main__":
    main()
