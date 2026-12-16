"""
Benchmark the HF-track models (InternVL3 / Phi-4-multimodal), producing the
EXACT same predictions JSONL + metrics layout as the Unsloth track so all
models sit in one comparable table.

    MTL_MODEL=internvl3-14b python -m mtl_finetune.benchmark_hf --mode base  --split all
    MTL_MODEL=internvl3-14b python -m mtl_finetune.benchmark_hf --mode finetuned --split test
    MTL_MODEL=phi4-mm        python -m mtl_finetune.benchmark_hf --mode finetuned --split test
    ... --metrics-only        # recompute metrics from an existing predictions file

Files are namespaced by model so the two tracks never overwrite each other:
    predictions_<model_key>_<mode>.jsonl
    metrics_<model_key>_<mode>.{txt,json}

Resumable (skips images already in the predictions file); the metric/report code
is imported directly from benchmark.py.
"""

import argparse
import json
import os

import pandas as pd

from mtl_finetune.config import CFG
from mtl_finetune import utils
from mtl_finetune.common import load_image
from mtl_finetune.hardware import apply_autotune
from mtl_finetune.hf_models import get_handler
from mtl_finetune.benchmark import compute_metrics, save_and_print, load_done

MAX_GEN_RETRIES = 2


def _tag(mode):
    return f"{CFG.model_key}_{mode}"


def prepare_runtime(mode):
    """Match eval resolution/seq to what the model trained with, if recorded."""
    tc = os.path.join(CFG.output_dir, f"train_config_{CFG.model_key}.json")
    if mode == "finetuned" and os.path.isfile(tc):
        with open(tc) as f:
            d = json.load(f)
        CFG.max_image_side = int(d.get("max_image_side", CFG.max_image_side))
        CFG.max_seq_length = int(d.get("max_seq_length", CFG.max_seq_length))
        print(f"[hf-bench] matching training settings: image_side={CFG.max_image_side} "
              f"seq_len={CFG.max_seq_length}")
    else:
        apply_autotune(CFG, role="eval")


def run_inference(handler, mode, split, limit):
    prepare_runtime(mode)
    if split == "all":
        df = utils.load_dataframe(CFG.csv_path, CFG.images_root)
    else:
        df = pd.read_parquet(os.path.join(CFG.splits_dir, f"{split}.parquet"))
    if limit:
        df = df.head(limit)

    pred_path = os.path.join(CFG.output_dir, f"predictions_{_tag(mode)}.jsonl")
    done = load_done(pred_path)
    # to_dict("records") preserves the ORIGINAL column names, including ones with
    # spaces like "OCR Text". df.itertuples() would rename those to positional
    # names (namedtuple fields can't contain spaces), breaking row[utils.COL_OCR].
    todo = [r for r in df.to_dict("records")
            if os.path.basename(r["abs_image_path"]) not in done]
    print(f"[hf-bench] model={CFG.model_key} mode={mode} split={split} | "
          f"rows={len(df)} done={len(done)} todo={len(todo)} -> {pred_path}")
    if not todo:
        print("[hf-bench] nothing to do")
        return pred_path

    if mode == "finetuned":
        adapter_dir = os.path.join(CFG.output_dir, f"adapter_{CFG.model_key}")
        if not os.path.isdir(adapter_dir):
            raise FileNotFoundError(
                f"No adapter at {adapter_dir}. Run `python -m mtl_finetune.train_hf` first.")
        model, processor = handler.load_infer(CFG, adapter_dir)
    else:
        model, processor = handler.load_base(CFG)

    with open(pred_path, "a", encoding="utf-8") as fp:
        for i, row in enumerate(todo):
            name = os.path.basename(row["abs_image_path"])
            gold = json.loads(row["target_text"])
            raw, pred, err = "", None, None
            try:
                image = load_image(row["abs_image_path"], CFG.max_image_side)
            except Exception as e:
                err = f"image_error: {type(e).__name__}: {e}"
            if err is None:
                for _ in range(MAX_GEN_RETRIES + 1):
                    try:
                        raw = handler.generate(model, processor, image,
                                               row[utils.COL_OCR], CFG)
                        pred = utils.parse_prediction(raw)
                        break
                    except Exception as e:  # noqa: BLE001
                        err = f"gen_error: {type(e).__name__}: {e}"
            if pred is None:
                pred = utils.parse_prediction("")
            rec = {"image": name, "gold": gold, "pred": pred, "raw_output": raw}
            if err:
                rec["error"] = err
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fp.flush()
            if (i + 1) % 25 == 0:
                print(f"[hf-bench]  {i + 1}/{len(todo)}")
    return pred_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "finetuned"], default="finetuned")
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--metrics-only", action="store_true")
    args = ap.parse_args()

    if CFG.model_track != "hf":
        raise SystemExit(
            f"MTL_MODEL={CFG.model_key} is not an 'hf' model. Use benchmark.py "
            f"for Qwen3-VL, or set MTL_MODEL=internvl3-14b / phi4-mm.")

    pred_path = os.path.join(CFG.output_dir, f"predictions_{_tag(args.mode)}.jsonl")
    if not args.metrics_only:
        handler = get_handler(CFG)
        pred_path = run_inference(handler, args.mode, args.split, args.limit)

    header = CFG.model_name + ("" if args.mode == "base" else "+lora")
    rep, _ = compute_metrics(_tag(args.mode), pred_path=pred_path, header_model=header)
    save_and_print(rep, args.mode, stub=f"metrics_{_tag(args.mode)}")


if __name__ == "__main__":
    main()
