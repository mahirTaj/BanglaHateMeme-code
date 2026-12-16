"""
Stage 2 — QLoRA vision fine-tuning with Unsloth (image + OCR text only).

Run (after prepare_data.py):
    python -m mtl_finetune.train

RESUMABLE: checkpoints are saved every CFG.save_steps into
<output_dir>/checkpoints. If the run is interrupted, just launch the same
command again — it auto-detects the latest checkpoint and continues from there
(optimizer state, LR schedule and step count are restored). Use --no-resume to
force a fresh run, or --fresh to also wipe old checkpoints.

TIME BUDGET: CFG.max_train_hours is a hard wall-clock safety cap (default 12h,
see README "Training time budget"). A callback stops training cleanly and saves
a checkpoint if the cap is hit; re-run the same command to resume and finish
the remaining epochs. Use --smoke-test to run a handful of steps first and
measure your actual seconds/step before committing to a full run.

Images are loaded lazily per batch (HuggingFace set_transform) so the full
image set never sits in RAM at once. The final LoRA adapter is saved to
CFG.adapter_dir.
"""

import argparse
import json
import os
import shutil

# Import unsloth FIRST — it patches transformers/trl for speed & lower VRAM.
from unsloth import FastVisionModel, is_bf16_supported
from unsloth.trainer import UnslothVisionDataCollator

import pandas as pd
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

from mtl_finetune.config import CFG
from mtl_finetune import utils
from mtl_finetune.hardware import apply_autotune
from mtl_finetune.common import TimeLimitCallback, load_image, resolve_resume_checkpoint


def make_dataset(parquet_path: str) -> Dataset:
    """Load a split and lazily turn each row into an Unsloth-style
    {"messages": [...]} conversation (image + OCR text -> gold JSON)."""
    df = pd.read_parquet(parquet_path)
    ds = Dataset.from_pandas(df, preserve_index=False)

    def _transform(batch):
        out = []
        for img_path, ocr, target in zip(
            batch["abs_image_path"], batch[utils.COL_OCR], batch["target_text"]
        ):
            msgs = utils.build_messages(ocr, target_text=target)
            msgs[1]["content"][0]["image"] = load_image(img_path, CFG.max_image_side)
            out.append(msgs)
        return {"messages": out}

    ds.set_transform(_transform)
    return ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-resume", action="store_true",
                    help="ignore existing checkpoints and start a fresh run")
    ap.add_argument("--fresh", action="store_true",
                    help="delete existing checkpoints, then start fresh")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="stop after N optimizer steps (overrides num_train_epochs); "
                         "use a small value (e.g. 20) to time a smoke test")
    ap.add_argument("--smoke-test", action="store_true",
                    help="shortcut for --max-steps 20 --no-resume: measure real "
                         "seconds/step before committing to a full run")
    args = ap.parse_args()
    if args.smoke_test and not args.max_steps:
        args.max_steps = 20
        args.no_resume = True

    # Detect the GPU and auto-tune batch/image/seq to its VRAM BEFORE building
    # the dataset (image_side/seq_len feed the collator). Env overrides win.
    eff = apply_autotune(CFG, role="train")

    ckpt_dir = os.path.join(CFG.output_dir, "checkpoints")
    if args.fresh and os.path.isdir(ckpt_dir):
        print(f"[train] --fresh: removing {ckpt_dir}")
        shutil.rmtree(ckpt_dir)

    print(f"[train] loading base model: {CFG.model_name}")
    model, processor = FastVisionModel.from_pretrained(
        CFG.model_name,
        load_in_4bit=CFG.load_in_4bit,
        use_gradient_checkpointing="unsloth",
        max_seq_length=CFG.max_seq_length,
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=CFG.finetune_vision_layers,
        finetune_language_layers=CFG.finetune_language_layers,
        finetune_attention_modules=CFG.finetune_attention_modules,
        finetune_mlp_modules=CFG.finetune_mlp_modules,
        r=CFG.lora_r,
        lora_alpha=CFG.lora_alpha,
        lora_dropout=CFG.lora_dropout,
        bias="none",
        random_state=CFG.seed,
    )

    train_ds = make_dataset(os.path.join(CFG.splits_dir, "train.parquet"))
    print(f"[train] train examples: {len(train_ds)}")

    use_bf16 = CFG.bf16 and is_bf16_supported()

    steps_per_epoch = -(-len(train_ds) // (
        CFG.per_device_train_batch_size * CFG.gradient_accumulation_steps))
    full_run_steps = round(steps_per_epoch * CFG.num_train_epochs)
    print(f"[train] ~{steps_per_epoch} optimizer steps/epoch -> "
          f"{'max_steps=' + str(args.max_steps) if args.max_steps else f'{full_run_steps} steps for {CFG.num_train_epochs} epochs'}")

    callbacks = []
    if CFG.max_train_hours and not args.max_steps:
        callbacks.append(TimeLimitCallback(CFG.max_train_hours * 3600))

    FastVisionModel.for_training(model)
    trainer = SFTTrainer(
        model=model,
        tokenizer=processor,
        data_collator=UnslothVisionDataCollator(model, processor),
        train_dataset=train_ds,
        callbacks=callbacks,
        args=SFTConfig(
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
            optim=CFG.optim,
            bf16=use_bf16,
            fp16=not use_bf16,
            seed=CFG.seed,
            output_dir=ckpt_dir,
            report_to="none",
            # parallel image decode keeps the GPU fed (Ryzen has plenty of cores)
            dataloader_num_workers=CFG.dataloader_num_workers,
            dataloader_pin_memory=True,
            # --- required for vision SFT ---
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            dataset_num_proc=1,
            max_seq_length=CFG.max_seq_length,
        ),
    )

    # ---- resume logic ---------------------------------------------------- #
    resume_ckpt = resolve_resume_checkpoint(ckpt_dir, CFG.resume, args.no_resume)
    if resume_ckpt:
        print(f"[train] RESUMING from {resume_ckpt}")
    else:
        print("[train] starting a fresh run")

    stats = trainer.train(resume_from_checkpoint=resume_ckpt)
    runtime_s = stats.metrics.get("train_runtime", 0)
    print(f"[train] metrics: {stats.metrics}")
    print(f"[train] elapsed: {runtime_s/3600:.2f}h "
          f"({stats.metrics.get('train_steps_per_second', 0):.3f} steps/s)")
    if args.max_steps:
        sec_per_step = runtime_s / max(args.max_steps, 1)
        print(f"[train] smoke test done — extrapolate: "
              f"{full_run_steps} steps * {sec_per_step:.2f}s/step "
              f"≈ {full_run_steps * sec_per_step / 3600:.2f}h for the full "
              f"{CFG.num_train_epochs}-epoch run")

    if args.smoke_test:
        print("[train] --smoke-test: NOT overwriting the final LoRA adapter "
              f"(a real adapter, if any, is left untouched at {CFG.adapter_dir}). "
              "Run without --smoke-test/--max-steps for a real training run.")
    else:
        print(f"[train] saving LoRA adapter -> {CFG.adapter_dir}")
        model.save_pretrained(CFG.adapter_dir)
        processor.save_pretrained(CFG.adapter_dir)
        # Record the effective preprocessing settings so benchmark.py evaluates
        # at the SAME image resolution / seq length the model was trained with,
        # even if it runs on a different-VRAM machine.
        with open(os.path.join(CFG.output_dir, "train_config.json"), "w") as f:
            json.dump(eff, f, indent=2)
    print("[train] done")


if __name__ == "__main__":
    main()
