"""
Stage 3 — evaluate on a split and report per-task metrics (image + OCR only).

Mirrors the conventions of benchmark_cot.py so results are directly comparable:
  * Hate / Meme            -> binary over all usable rows.
  * Protected Categories   -> multi-label over the GOLD-HATE subset only.
  * Attack Type            -> single-label over the GOLD-HATE subset only.
  * Meme Subcategory       -> single-label over the GOLD-MEME subset only.
  * A missing/None conditional prediction is scored as the "__none__" class.
  * Predictions with no usable JSON are counted as failed/missing and excluded.

RESUMABLE: predictions stream to predictions_<mode>.jsonl and each already-done
image is skipped on restart. Metrics are always (re)computed by reading the full
JSONL, so an interrupted+resumed run yields the same numbers as one clean run.

  # zero-shot baseline of the BASE model over the whole dataset
  python -m mtl_finetune.benchmark --mode base --split all

  # fine-tuned model on the held-out test split (resumes if interrupted)
  python -m mtl_finetune.benchmark --mode finetuned --split test

  # recompute metrics only, from an existing predictions file
  python -m mtl_finetune.benchmark --mode finetuned --metrics-only

Outputs (CFG.output_dir):
  predictions_<mode>.jsonl  — per-example gold vs predicted vs raw output
  metrics_<mode>.json       — all numeric metrics
  metrics_<mode>.txt        — report in the reference layout
"""

import argparse
import json
import os

# NOTE: unsloth is imported lazily inside load_model() — NOT at module top —
# so that benchmark_hf.py (HF/PEFT track, separate venv WITHOUT unsloth) can
# reuse this module's metric/report functions (compute_metrics, save_and_print,
# load_done) without needing unsloth installed.

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    hamming_loss,
    precision_recall_fscore_support,
)
from sklearn.preprocessing import MultiLabelBinarizer

from mtl_finetune.config import CFG
from mtl_finetune import utils
from mtl_finetune.hardware import apply_autotune

MAX_GEN_RETRIES = 2


def prepare_runtime(mode: str):
    """Set the effective image_side / seq_len for this run. For a fine-tuned
    model, prefer the settings saved at training time so evaluation matches the
    resolution the model actually saw — even on a different-VRAM machine.
    Otherwise fall back to VRAM autotune (relevant for the zero-shot baseline)."""
    tc_path = os.path.join(CFG.output_dir, "train_config.json")
    if mode == "finetuned" and os.path.isfile(tc_path):
        with open(tc_path) as f:
            tc = json.load(f)
        CFG.max_image_side = int(tc.get("max_image_side", CFG.max_image_side))
        CFG.max_seq_length = int(tc.get("max_seq_length", CFG.max_seq_length))
        print(f"[bench] matching training settings from {tc_path}: "
              f"image_side={CFG.max_image_side} seq_len={CFG.max_seq_length}")
    else:
        apply_autotune(CFG, role="eval")


# --------------------------------------------------------------------------- #
# Model + generation
# --------------------------------------------------------------------------- #
def load_model(mode: str):
    from unsloth import FastVisionModel  # lazy: only the Unsloth track needs it
    src = CFG.adapter_dir if mode == "finetuned" else CFG.model_name
    if mode == "finetuned" and not os.path.isdir(src):
        raise FileNotFoundError(
            f"No adapter at {src}. Run `python -m mtl_finetune.train` first."
        )
    print(f"[bench] loading ({mode}): {src}")
    model, processor = FastVisionModel.from_pretrained(
        src, load_in_4bit=CFG.load_in_4bit, max_seq_length=CFG.max_seq_length,
    )
    FastVisionModel.for_inference(model)
    return model, processor


def load_image(path: str) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if CFG.max_image_side and max(img.size) > CFG.max_image_side:
        img.thumbnail((CFG.max_image_side, CFG.max_image_side))
    return img


@torch.inference_mode()
def generate(model, processor, image, ocr) -> str:
    messages = utils.build_messages(ocr, target_text=None)
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
    inputs = processor(
        images=image, text=prompt, add_special_tokens=False, return_tensors="pt",
    ).to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=CFG.max_new_tokens,
        do_sample=CFG.gen_temperature > 0,
        temperature=CFG.gen_temperature if CFG.gen_temperature > 0 else None,
        use_cache=True,
    )
    gen = out[0][inputs["input_ids"].shape[1]:]
    return processor.decode(gen, skip_special_tokens=True)


# --------------------------------------------------------------------------- #
# Resumable inference loop
# --------------------------------------------------------------------------- #
def load_done(pred_path):
    done = set()
    if os.path.exists(pred_path):
        with open(pred_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["image"])
                except Exception:
                    pass
    return done


def run_inference(mode, split, limit):
    prepare_runtime(mode)
    if split == "all":
        df = utils.load_dataframe(CFG.csv_path, CFG.images_root)
    else:
        df = pd.read_parquet(os.path.join(CFG.splits_dir, f"{split}.parquet"))
    if limit:
        df = df.head(limit)

    pred_path = os.path.join(CFG.output_dir, f"predictions_{mode}.jsonl")
    done = load_done(pred_path)

    # to_dict("records") preserves original column names incl. spaces ("OCR Text");
    # df.itertuples() would rename those to positional names and break row[COL_OCR].
    todo = [r for r in df.to_dict("records")
            if os.path.basename(r["abs_image_path"]) not in done]
    print(f"[bench] mode={mode} split={split} | rows={len(df)} "
          f"done={len(done)} todo={len(todo)} -> {pred_path}")
    if not todo:
        print("[bench] nothing to do (all rows already predicted)")
        return pred_path

    model, processor = load_model(mode)

    with open(pred_path, "a", encoding="utf-8") as fp:
        for i, row in enumerate(todo):
            name = os.path.basename(row["abs_image_path"])
            gold = json.loads(row["target_text"])
            raw, pred, err = "", None, None
            try:
                image = load_image(row["abs_image_path"])
            except Exception as e:  # unreadable image
                err = f"image_error: {type(e).__name__}: {e}"

            if err is None:
                for attempt in range(MAX_GEN_RETRIES + 1):
                    try:
                        raw = generate(model, processor, image, row[utils.COL_OCR])
                        pred = utils.parse_prediction(raw)
                        break
                    except Exception as e:  # noqa: BLE001
                        err = f"gen_error: {type(e).__name__}: {e}"
            if pred is None:
                pred = utils.parse_prediction("")  # _parse_ok = False

            rec = {"image": name, "gold": gold, "pred": pred, "raw_output": raw}
            if err:
                rec["error"] = err
            fp.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fp.flush()
            if (i + 1) % 25 == 0:
                print(f"[bench]  {i + 1}/{len(todo)}")
    return pred_path


# --------------------------------------------------------------------------- #
# Metrics (read from the JSONL so resumed runs accumulate correctly)
# --------------------------------------------------------------------------- #
def _binary(gold, pred, positive, labels):
    p, r, f1, _ = precision_recall_fscore_support(
        gold, pred, labels=[positive], average=None, zero_division=0)
    return {
        "n": len(gold),
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(gold, pred, labels=labels, average="weighted", zero_division=0),
        f"precision_{positive}": float(p[0]),
        f"recall_{positive}": float(r[0]),
        f"f1_{positive}": float(f1[0]),
        "confusion_matrix": confusion_matrix(gold, pred, labels=labels).tolist(),
        "labels_order": labels,
    }


def _singlelabel(gold, pred, base_labels):
    """gold/pred are token-or-None; None -> '__none__'. Extra '__none__' class
    is added only if it actually occurs (matches benchmark_cot.py)."""
    yt = [g or utils.NONE_TOKEN for g in gold]
    yp = [p or utils.NONE_TOKEN for p in pred]
    labels = list(base_labels)
    if utils.NONE_TOKEN in set(yt + yp):
        labels = labels + [utils.NONE_TOKEN]
    p, r, f1, s = precision_recall_fscore_support(
        yt, yp, labels=labels, average=None, zero_division=0)
    per = {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                       "f1": float(f1[i]), "support": int(s[i])}
           for i in range(len(labels))}
    return {
        "n": len(gold),
        "accuracy": accuracy_score(yt, yp),
        "macro_f1": f1_score(yt, yp, labels=labels, average="macro", zero_division=0),
        "weighted_f1": f1_score(yt, yp, labels=labels, average="weighted", zero_division=0),
        "per_label": per,
    }


def _multilabel(gold_lists, pred_lists, labels):
    mlb = MultiLabelBinarizer(classes=labels)
    yt = mlb.fit_transform(gold_lists)
    yp = mlb.transform([[x for x in pl if x in labels] for pl in pred_lists])
    p, r, f1, s = precision_recall_fscore_support(yt, yp, average=None, zero_division=0)
    per = {labels[i]: {"precision": float(p[i]), "recall": float(r[i]),
                       "f1": float(f1[i]), "support": int(s[i])}
           for i in range(len(labels))}
    return {
        "n": len(gold_lists),
        "subset_accuracy_exact_match": accuracy_score(yt, yp),
        "hamming_loss": float(hamming_loss(yt, yp)),
        "micro_f1": f1_score(yt, yp, average="micro", zero_division=0),
        "macro_f1": f1_score(yt, yp, average="macro", zero_division=0),
        "weighted_f1": f1_score(yt, yp, average="weighted", zero_division=0),
        "samples_f1": f1_score(yt, yp, average="samples", zero_division=0),
        "per_label": per,
    }


def compute_metrics(mode, pred_path=None, header_model=None):
    if pred_path is None:
        pred_path = os.path.join(CFG.output_dir, f"predictions_{mode}.jsonl")
    if not os.path.exists(pred_path):
        raise SystemExit(f"No predictions file at {pred_path}. Run inference first.")

    n_total, usable = 0, []
    with open(pred_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            n_total += 1
            rec = json.loads(line)
            pred = rec.get("pred", {})
            if pred.get("_parse_ok") and pred.get("hate_label") and pred.get("meme_label"):
                usable.append((rec["gold"], pred))

    golds = [g for g, _ in usable]
    preds = [p for _, p in usable]

    if header_model is None:
        header_model = CFG.model_name if mode == "base" else f"{CFG.model_name}+lora"
    rep = {
        "mode": mode,
        "model": header_model,
        "n_dataset": n_total,
        "n_predicted_usable": len(usable),
        "n_failed_or_missing": n_total - len(usable),
    }
    if not usable:
        rep.update({k: {"n": 0} for k in
                    ("hate_label", "meme_label", "protected_categories",
                     "attack_type", "meme_subcategory")})
        return rep, pred_path

    rep["hate_label"] = _binary(
        [g["hate_label"] for g in golds], [p["hate_label"] for p in preds],
        "hate", utils.HATE_LABELS)
    rep["meme_label"] = _binary(
        [g["meme_label"] for g in golds], [p["meme_label"] for p in preds],
        "meme", utils.MEME_LABELS)

    hi = [i for i, g in enumerate(golds) if g["hate_label"] == "hate"]
    rep["protected_categories"] = (
        _multilabel([golds[i]["protected_categories"] for i in hi],
                    [preds[i]["protected_categories"] for i in hi],
                    utils.PROTECTED_CATEGORIES) if hi else {"n": 0})
    rep["attack_type"] = (
        _singlelabel([golds[i]["attack_type"] for i in hi],
                     [preds[i]["attack_type"] for i in hi],
                     utils.ATTACK_TYPES) if hi else {"n": 0})

    mi = [i for i, g in enumerate(golds) if g["meme_label"] == "meme"]
    rep["meme_subcategory"] = (
        _singlelabel([golds[i]["meme_subcategory"] for i in mi],
                     [preds[i]["meme_subcategory"] for i in mi],
                     list(utils.MEME_SUBCATEGORIES.keys())) if mi else {"n": 0})
    return rep, pred_path


# --------------------------------------------------------------------------- #
# Text report (reference layout)
# --------------------------------------------------------------------------- #
def render_report(rep):
    bar = "=" * 64
    L = [bar, f" FINETUNE BENCHMARK — mode={rep['mode']}  model={rep['model']}", bar,
         f" dataset rows           : {rep['n_dataset']}",
         f" usable predictions     : {rep['n_predicted_usable']}",
         f" failed/missing         : {rep['n_failed_or_missing']}"]

    h = rep["hate_label"]
    if h.get("n"):
        L += ["\n-- Hate Label (binary, positive=hate) --",
              f"  accuracy={h['accuracy']:.4f}  macro_f1={h['macro_f1']:.4f}  weighted_f1={h['weighted_f1']:.4f}",
              f"  precision_hate={h['precision_hate']:.4f}  recall_hate={h['recall_hate']:.4f}  f1_hate={h['f1_hate']:.4f}",
              f"  confusion (rows={h['labels_order']}): {h['confusion_matrix']}"]

    m = rep["meme_label"]
    if m.get("n"):
        L += ["\n-- Meme Label (binary, positive=meme) --",
              f"  accuracy={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  weighted_f1={m['weighted_f1']:.4f}",
              f"  precision_meme={m['precision_meme']:.4f}  recall_meme={m['recall_meme']:.4f}  f1_meme={m['f1_meme']:.4f}",
              f"  confusion (rows={m['labels_order']}): {m['confusion_matrix']}"]

    p = rep["protected_categories"]
    L.append(f"\n-- Protected Categories (multi-label, gold-hate rows={p.get('n', 0)}) --")
    if p.get("n"):
        L += [f"  micro_f1={p['micro_f1']:.4f}  macro_f1={p['macro_f1']:.4f}  "
              f"weighted_f1={p['weighted_f1']:.4f}  samples_f1={p['samples_f1']:.4f}",
              f"  exact_match(subset_acc)={p['subset_accuracy_exact_match']:.4f}  "
              f"hamming_loss={p['hamming_loss']:.4f}"]
        for lab, d in p["per_label"].items():
            L.append(f"    {lab:<24} P={d['precision']:.3f} R={d['recall']:.3f} "
                     f"F1={d['f1']:.3f} (n={d['support']})")

    a = rep["attack_type"]
    L.append(f"\n-- Attack Type (single-label, gold-hate rows={a.get('n', 0)}) --")
    if a.get("n"):
        L.append(f"  accuracy={a['accuracy']:.4f}  macro_f1={a['macro_f1']:.4f}  weighted_f1={a['weighted_f1']:.4f}")
        for lab, d in a["per_label"].items():
            if d["support"] > 0:
                L.append(f"    {lab:<28} P={d['precision']:.3f} R={d['recall']:.3f} "
                         f"F1={d['f1']:.3f} (n={d['support']})")

    s = rep["meme_subcategory"]
    L.append(f"\n-- Meme Subcategory (single-label, gold-meme rows={s.get('n', 0)}) --")
    if s.get("n"):
        L.append(f"  accuracy={s['accuracy']:.4f}  macro_f1={s['macro_f1']:.4f}  weighted_f1={s['weighted_f1']:.4f}")
        for lab, d in s["per_label"].items():
            if d["support"] > 0:
                L.append(f"    {lab:<10} P={d['precision']:.3f} R={d['recall']:.3f} "
                         f"F1={d['f1']:.3f} (n={d['support']})")
    L.append(bar)
    return "\n".join(L)


def save_and_print(rep, mode, stub=None):
    stub = stub or f"metrics_{mode}"
    with open(os.path.join(CFG.output_dir, f"{stub}.json"), "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=2)
    txt = render_report(rep)
    txt_path = os.path.join(CFG.output_dir, f"{stub}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(txt + "\n")
    print("\n" + txt)
    print(f"\n[bench] saved: {txt_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["base", "finetuned"], default="finetuned")
    ap.add_argument("--split", choices=["test", "val", "all"], default="test")
    ap.add_argument("--limit", type=int, default=0, help="evaluate only first N (debug)")
    ap.add_argument("--metrics-only", action="store_true",
                    help="skip inference; recompute metrics from the predictions file")
    ap.add_argument("--predictions-file", default=None,
                    help="override predictions JSONL path (metrics-only)")
    args = ap.parse_args()

    if not args.metrics_only:
        run_inference(args.mode, args.split, args.limit)

    rep, _ = compute_metrics(args.mode, pred_path=args.predictions_file)
    save_and_print(rep, args.mode)


if __name__ == "__main__":
    main()
