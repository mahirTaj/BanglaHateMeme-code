import os
import json
import argparse

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from sklearn.metrics import f1_score

from dataset import ThesisDataset
from model import FusionModel
from utils import compute_metrics, plot_confusion_matrix, plot_roc_curve


def collect_probs(model, loader, device):
    """Return hate/meme (true, prob-of-class-1) arrays for a loader."""
    hate_t, hate_pr, meme_t, meme_pr = [], [], [], []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Inference"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            pixel_values = batch['pixel_values'].to(device)
            hate_logits, meme_logits = model(input_ids, attention_mask, pixel_values)
            hate_pr.extend(F.softmax(hate_logits, 1)[:, 1].cpu().numpy())
            meme_pr.extend(F.softmax(meme_logits, 1)[:, 1].cpu().numpy())
            hate_t.extend(batch['hate_label'].numpy())
            meme_t.extend(batch['meme_label'].numpy())
    return (np.array(hate_t), np.array(hate_pr)), (np.array(meme_t), np.array(meme_pr))


def best_threshold(y_true, y_prob):
    """Threshold in [0.05, 0.95] that maximises macro-F1 on the given set."""
    best_t, best = 0.5, -1.0
    for t in np.linspace(0.05, 0.95, 19):
        f1 = f1_score(y_true, (y_prob >= t).astype(int), average='macro', zero_division=0)
        if f1 > best:
            best, best_t = f1, t
    return float(best_t)


def load_config(args):
    cfg_path = os.path.join(os.path.dirname(args.checkpoint_path), "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
        print(f"Loaded architecture config from {cfg_path}")
        return cfg
    print("WARNING: config.json not found, falling back to CLI defaults.")
    return {"text_model": args.text_model, "image_model": args.image_model,
            "fusion": args.fusion, "proj_dim": args.proj_dim}


def evaluate(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    cfg = load_config(args)

    full = ThesisDataset(args.csv_path, args.img_dir,
                         text_model=cfg["text_model"], image_model=cfg["image_model"])

    # Reuse the exact split saved by train.py.
    split_path = os.path.join(os.path.dirname(args.checkpoint_path), "split.json")
    if os.path.exists(split_path):
        with open(split_path) as f:
            split = json.load(f)
        val_idx, test_idx = split["val"], split["test"]
    else:
        print("WARNING: split.json not found; evaluating on the whole dataset.")
        val_idx = test_idx = list(range(len(full)))
    print(f"Val {len(val_idx)} | Test {len(test_idx)}")

    val_loader = DataLoader(Subset(full, val_idx), batch_size=args.batch_size, num_workers=args.num_workers)
    test_loader = DataLoader(Subset(full, test_idx), batch_size=args.batch_size, num_workers=args.num_workers)

    model = FusionModel(text_model=cfg["text_model"], image_model=cfg["image_model"],
                        fusion=cfg["fusion"], proj_dim=cfg["proj_dim"]).to(device)
    if not os.path.exists(args.checkpoint_path):
        print(f"ERROR: checkpoint not found at {args.checkpoint_path}")
        return
    model.load_state_dict(torch.load(args.checkpoint_path, map_location=device))
    model.eval()

    # 1) Tune decision thresholds on VALIDATION (never on test).
    (v_ht, v_hp), (v_mt, v_mp) = collect_probs(model, val_loader, device)
    hate_thr = best_threshold(v_ht, v_hp)
    meme_thr = best_threshold(v_mt, v_mp)
    print(f"Tuned thresholds -> hate {hate_thr:.2f} | meme {meme_thr:.2f}")

    # 2) Report on the held-out TEST set.
    (ht, hp), (mt, mp) = collect_probs(model, test_loader, device)
    os.makedirs(args.results_dir, exist_ok=True)
    lines = []

    for name, y_true, y_prob, thr, classes in [
        ("Hate", ht, hp, hate_thr, ['Non-Hate', 'Hate']),
        ("Meme", mt, mp, meme_thr, ['Non-Meme', 'Meme']),
    ]:
        pred_05 = (y_prob >= 0.5).astype(int)
        pred_tuned = (y_prob >= thr).astype(int)

        print(f"\n===== {name} @ argmax(0.5) =====")
        m05 = compute_metrics(y_true, pred_05, task_name=name)
        print(f"\n===== {name} @ tuned({thr:.2f}) =====")
        mt_ = compute_metrics(y_true, pred_tuned, task_name=name)

        plot_confusion_matrix(y_true, pred_tuned, classes=classes,
                              title=f'{name} Confusion (thr={thr:.2f})',
                              save_path=os.path.join(args.results_dir, f'{name.lower()}_cm.png'))
        auc_v = plot_roc_curve(y_true, y_prob, title=f'{name} ROC',
                               save_path=os.path.join(args.results_dir, f'{name.lower()}_roc.png'))

        lines += [
            f"--- {name} (test) ---",
            f"AUC: {auc_v:.4f}",
            f"[0.5]   acc {m05[name+'_acc']:.4f} | F1 {m05[name+'_f1_macro']:.4f} | "
            f"P {m05[name+'_precision_macro']:.4f} | R {m05[name+'_recall_macro']:.4f}",
            f"[{thr:.2f}] acc {mt_[name+'_acc']:.4f} | F1 {mt_[name+'_f1_macro']:.4f} | "
            f"P {mt_[name+'_precision_macro']:.4f} | R {mt_[name+'_recall_macro']:.4f}",
            "",
        ]

    with open(os.path.join(args.results_dir, "evaluation_summary.txt"), "w") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines))
    print(f"Saved plots + summary to {os.path.abspath(args.results_dir)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv_path", type=str, default="data/dataset.csv")
    p.add_argument("--img_dir", type=str, default="data")
    p.add_argument("--checkpoint_path", type=str, default="checkpoints/best_model.pth")
    p.add_argument("--results_dir", type=str, default="results")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    # Fallbacks only used if config.json is missing next to the checkpoint.
    p.add_argument("--text_model", type=str, default="csebuetnlp/banglabert")
    p.add_argument("--image_model", type=str, default="google/vit-base-patch16-224")
    p.add_argument("--fusion", type=str, default="concat")
    p.add_argument("--proj_dim", type=int, default=768)
    args = p.parse_args()
    evaluate(args)
