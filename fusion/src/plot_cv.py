"""Regenerate confusion matrices + ROC curves for a completed K-fold CV run.

CV training (train.py) only saves per-fold metrics and the per-fold best weights
(best_model_fold{k}.pth). It never stores predictions/probabilities, so confusion
matrices (need predicted labels) and ROC curves (need predicted probabilities)
cannot be drawn from the saved CSVs. This script rebuilds them by re-running
*inference only* (no training) with the saved fold checkpoints:

  1. Read the run's config.json (model + folds + seed) so the setup matches exactly.
  2. Reproduce the StratifiedKFold splits (same seed as training).
  3. For each fold, load best_model_fold{k}.pth and predict on that fold's held-out
     test set -> collect out-of-fold (OOF) true labels, probabilities, predictions.
  4. Aggregate across folds and save, into results_dir:
        oof_predictions.csv
        confusion_matrix_hate.png / confusion_matrix_meme.png   (threshold 0.5)
        roc_hate.png / roc_meme.png                             (with AUC)
        roc_auc.txt

Runs on GPU if available, otherwise CPU (inference is light enough for a laptop).
"""
import os
import json
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report

from dataset import ThesisDataset
from train import build_model
from utils import set_seed, plot_confusion_matrix, plot_roc_curve


def load_run_config(output_dir):
    """Model/fold settings come from the run's own config.json (must match the checkpoints)."""
    cfg_path = os.path.join(output_dir, "config.json")
    assert os.path.exists(cfg_path), (
        f"config.json not found in {output_dir}. It is saved alongside the fold "
        f"checkpoints; add the completed run's Output as an input so it gets restored.")
    with open(cfg_path) as f:
        return json.load(f)


@torch.no_grad()
def predict_fold(model, loader, device):
    """Return (hate_true, hate_prob, meme_true, meme_prob) for one loader. prob = P(class 1)."""
    model.eval()
    ht, hpr, mt, mpr = [], [], [], []
    for batch in loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        pixel_values = batch['pixel_values'].to(device)
        hate_logits, meme_logits = model(input_ids, attention_mask, pixel_values)
        hpr.extend(F.softmax(hate_logits, dim=1)[:, 1].cpu().numpy())
        mpr.extend(F.softmax(meme_logits, dim=1)[:, 1].cpu().numpy())
        ht.extend(batch['hate_label'].numpy())
        mt.extend(batch['meme_label'].numpy())
    return np.array(ht), np.array(hpr), np.array(mt), np.array(mpr)


def main(args):
    cfg = load_run_config(args.output_dir)
    text_model = cfg["text_model"]
    image_model = cfg["image_model"]
    fusion = cfg["fusion"]
    proj_dim = cfg.get("proj_dim", 256)
    folds = cfg.get("folds", 5)
    seed = cfg.get("seed", 42)
    batch_size = cfg.get("batch_size", 16)
    num_workers = cfg.get("num_workers", 2)

    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Regenerating plots for: text={text_model} | image={image_model} | "
          f"fusion={fusion} | folds={folds}")

    ds = ThesisDataset(args.csv_path, args.img_dir, text_model=text_model, image_model=image_model)
    labels = ds.get_labels()
    hate_labels, meme_labels = labels['hate'], labels['meme']
    all_idx = np.arange(len(ds))

    # A model with these backbones is identical across folds; build once, reload weights per fold.
    model = build_model(argparse.Namespace(text_model=text_model, image_model=image_model,
                                           fusion=fusion, proj_dim=proj_dim), device)

    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    oof = []  # one row per held-out sample, across all folds
    for k, (_, test_idx) in enumerate(skf.split(all_idx, hate_labels[all_idx]), start=1):
        ckpt = os.path.join(args.output_dir, f"best_model_fold{k}.pth")
        if not os.path.exists(ckpt):
            print(f"WARNING: {ckpt} missing -> skipping fold {k}. "
                  f"(Add all best_model_fold*.pth for the full CV plots.)")
            continue
        model.load_state_dict(torch.load(ckpt, map_location=device))
        loader = DataLoader(Subset(ds, test_idx), batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
        ht, hpr, mt, mpr = predict_fold(model, loader, device)
        print(f"Fold {k}: {len(test_idx)} held-out samples predicted")
        for i, idx in enumerate(test_idx):
            oof.append({'sample_idx': int(idx), 'fold': k,
                        'hate_true': int(ht[i]), 'hate_prob': float(hpr[i]),
                        'hate_pred': int(hpr[i] >= 0.5),
                        'meme_true': int(mt[i]), 'meme_prob': float(mpr[i]),
                        'meme_pred': int(mpr[i] >= 0.5)})

    assert oof, "No fold checkpoints found -> nothing to plot. Check --output_dir."
    df = pd.DataFrame(oof).sort_values(['fold', 'sample_idx'])
    os.makedirs(args.results_dir, exist_ok=True)
    df.to_csv(os.path.join(args.results_dir, "oof_predictions.csv"), index=False)

    header = (f"Out-of-fold CV ({df['fold'].nunique()} folds) | "
              f"text={text_model} | image={image_model} | fusion={fusion}")
    auc_lines = [header, ""]
    report_lines = [header, ""]
    for task, classes in [("hate", ["Not Hate", "Hate"]), ("meme", ["Not Meme", "Meme"])]:
        y_true = df[f'{task}_true'].values
        y_pred = df[f'{task}_pred'].values
        y_prob = df[f'{task}_prob'].values
        plot_confusion_matrix(
            y_true, y_pred, classes=classes,
            title=f"{task.capitalize()} Confusion Matrix (OOF, thr=0.5)",
            save_path=os.path.join(args.results_dir, f"confusion_matrix_{task}.png"))
        roc_auc = plot_roc_curve(
            y_true, y_prob, title=f"{task.capitalize()} ROC (OOF)",
            save_path=os.path.join(args.results_dir, f"roc_{task}.png"))
        auc_lines.append(f"{task}_roc_auc : {roc_auc:.4f}")
        print(f"{task}: ROC AUC = {roc_auc:.4f}")

        # Same table as the per-fold log, but aggregated over all out-of-fold samples.
        report = classification_report(y_true, y_pred, target_names=classes, zero_division=0)
        report_lines += [f"--- {task.capitalize()} Classification Report (OOF) ---", report, ""]

    with open(os.path.join(args.results_dir, "roc_auc.txt"), "w") as f:
        f.write("\n".join(auc_lines))
    with open(os.path.join(args.results_dir, "classification_report.txt"), "w") as f:
        f.write("\n".join(report_lines))
    print("\n" + "\n".join(report_lines))
    print(f"Saved confusion matrices + ROC + classification_report.txt + "
          f"oof_predictions.csv to {args.results_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Confusion matrix + ROC for a completed CV run")
    p.add_argument("--csv_path", type=str, required=True)
    p.add_argument("--img_dir", type=str, required=True)
    p.add_argument("--output_dir", type=str, required=True,
                   help="Checkpoints dir containing best_model_fold*.pth and config.json")
    p.add_argument("--results_dir", type=str, required=True, help="Where to save the PNGs/CSV")
    main(p.parse_args())
