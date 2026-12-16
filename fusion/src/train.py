import os
import json
import argparse

import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup
from sklearn.model_selection import StratifiedKFold, train_test_split

from dataset import ThesisDataset
from model import FusionModel, FUSION_REGISTRY
from utils import get_class_weights, compute_metrics, set_seed, FocalLoss


# ---------------------------------------------------------------------------
# Shared building blocks
# ---------------------------------------------------------------------------
def build_criterion(args, weights):
    if args.loss == "focal":
        return FocalLoss(alpha=weights, gamma=args.focal_gamma)
    return nn.CrossEntropyLoss(weight=weights)


def build_model(args, device):
    return FusionModel(text_model=args.text_model, image_model=args.image_model,
                       fusion=args.fusion, proj_dim=args.proj_dim).to(device)


def build_optim(model, train_loader, args):
    # Discriminative LR: lower for pretrained backbones, higher for fusion/heads.
    backbone_ids = set(map(id, model.text_encoder.parameters())) | set(map(id, model.image_encoder.parameters()))
    backbone = [p for p in model.parameters() if id(p) in backbone_ids]
    heads = [p for p in model.parameters() if id(p) not in backbone_ids]
    optimizer = torch.optim.AdamW([
        {"params": backbone, "lr": args.lr},
        {"params": heads, "lr": args.head_lr},
    ], weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp and torch.cuda.is_available())
    return optimizer, scheduler, scaler


def build_train_loader(ds_aug, idx, hate_weights, hate_labels, args):
    sub = Subset(ds_aug, idx)
    if args.sampler:
        w = torch.tensor([hate_weights[int(hate_labels[i])].item() for i in idx], dtype=torch.double)
        sampler = WeightedRandomSampler(w, num_samples=len(w), replacement=True)
        return DataLoader(sub, batch_size=args.batch_size, sampler=sampler, num_workers=args.num_workers)
    return DataLoader(sub, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)


def build_eval_loader(ds_plain, idx, args):
    return DataLoader(Subset(ds_plain, idx), batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)


def run_epoch(model, loader, device, hate_crit, meme_crit, args,
              optimizer=None, scheduler=None, scaler=None):
    """One pass. optimizer given -> train mode, else eval. Predictions use argmax (thr=0.5)."""
    train = optimizer is not None
    model.train() if train else model.eval()

    total_loss = 0.0
    hate_p, hate_t, meme_p, meme_t = [], [], [], []
    for batch in tqdm(loader, desc="Training" if train else "Eval"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        pixel_values = batch['pixel_values'].to(device)
        hate_labels = batch['hate_label'].to(device)
        meme_labels = batch['meme_label'].to(device)

        with torch.set_grad_enabled(train):
            with torch.autocast(device_type=device.type, enabled=args.amp and device.type == 'cuda'):
                hate_logits, meme_logits = model(input_ids, attention_mask, pixel_values)
                loss = args.hate_loss_weight * hate_crit(hate_logits, hate_labels) \
                    + meme_crit(meme_logits, meme_labels)
            if train:
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                if scheduler is not None:
                    scheduler.step()

        total_loss += loss.item()
        hate_p.extend(torch.argmax(hate_logits, 1).cpu().numpy())
        hate_t.extend(hate_labels.cpu().numpy())
        meme_p.extend(torch.argmax(meme_logits, 1).cpu().numpy())
        meme_t.extend(meme_labels.cpu().numpy())

    return total_loss / len(loader), (hate_t, hate_p), (meme_t, meme_p)


def fit(model, train_loader, val_loader, device, args, hate_crit, meme_crit, ckpt_path):
    """Train with early stopping on val hate-F1; reload best weights before returning.

    Every epoch a full-state checkpoint (model + optimizer + scheduler + AMP scaler +
    epoch + counters + history) is written next to ckpt_path as '<name>.last.pth'. With
    --resume, training reloads that file and continues from the next epoch instead of
    starting over -- so an interrupted local run doesn't lose progress.
    """
    optimizer, scheduler, scaler = build_optim(model, train_loader, args)
    best_f1, no_improve, history, start_epoch = 0.0, 0, [], 0

    root, ext = os.path.splitext(ckpt_path)
    last_path = root + ".last" + ext
    if args.resume and os.path.exists(last_path):
        state = torch.load(last_path, map_location=device)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        scaler.load_state_dict(state['scaler'])
        best_f1, no_improve = state['best_f1'], state['no_improve']
        history, start_epoch = state['history'], state['epoch'] + 1
        print(f"Resumed from {last_path}: continuing at epoch {start_epoch + 1}, "
              f"best Hate F1 so far {best_f1:.4f}")
        if start_epoch >= args.epochs:
            print("Already completed all epochs; loading best weights.")
            model.load_state_dict(torch.load(ckpt_path, map_location=device))
            return history, best_f1

    for epoch in range(start_epoch, args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        tr_loss, _, _ = run_epoch(model, train_loader, device, hate_crit, meme_crit, args,
                                  optimizer=optimizer, scheduler=scheduler, scaler=scaler)
        val_loss, (ht, hp), (mt, mp) = run_epoch(model, val_loader, device, hate_crit, meme_crit, args)
        hate_m = compute_metrics(ht, hp, task_name="Hate")
        meme_m = compute_metrics(mt, mp, task_name="Meme")
        print(f"Train loss {tr_loss:.4f} | Val loss {val_loss:.4f}")

        history.append({
            'epoch': epoch + 1, 'train_loss': tr_loss, 'val_loss': val_loss,
            'hate_f1': hate_m['Hate_f1_macro'], 'hate_acc': hate_m['Hate_acc'],
            'hate_precision': hate_m['Hate_precision_macro'], 'hate_recall': hate_m['Hate_recall_macro'],
            'meme_f1': meme_m['Meme_f1_macro'], 'meme_acc': meme_m['Meme_acc'],
            'meme_precision': meme_m['Meme_precision_macro'], 'meme_recall': meme_m['Meme_recall_macro'],
        })

        curr = hate_m['Hate_f1_macro']
        if curr > best_f1:
            best_f1, no_improve = curr, 0
            torch.save(model.state_dict(), ckpt_path)
            print(f"New best saved (Hate F1 {best_f1:.4f})")
        else:
            no_improve += 1
            print(f"Early-stop counter: {no_improve}/{args.patience}")

        # Full-state checkpoint for --resume (written every epoch, after best/counter update).
        torch.save({
            'epoch': epoch, 'model': model.state_dict(),
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(),
            'scaler': scaler.state_dict(), 'best_f1': best_f1,
            'no_improve': no_improve, 'history': history,
        }, last_path)

        if no_improve >= args.patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    # fit() finished (converged or early-stopped): the resume checkpoint is no longer needed.
    if os.path.exists(last_path):
        os.remove(last_path)
    return history, best_f1


def load_datasets(args):
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.05),
    ])
    ds_plain = ThesisDataset(args.csv_path, args.img_dir,
                             text_model=args.text_model, image_model=args.image_model)
    ds_aug = ThesisDataset(args.csv_path, args.img_dir,
                           text_model=args.text_model, image_model=args.image_model,
                           transform=train_transform)
    return ds_plain, ds_aug


def save_config(args):
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)


# ---------------------------------------------------------------------------
# Single 70/15/15 split (evaluate.py reports on the held-out test set)
# ---------------------------------------------------------------------------
def train_single(args, ds_plain, ds_aug, device):
    labels = ds_plain.get_labels()
    hate_labels, meme_labels = labels['hate'], labels['meme']
    n = min(50, len(ds_plain)) if args.fast_dev_run else len(ds_plain)

    all_idx = np.arange(n)
    trainval_idx, test_idx = train_test_split(
        all_idx, test_size=args.test_ratio, stratify=hate_labels[all_idx], random_state=args.seed)
    inner_val = args.val_ratio / (1 - args.test_ratio)
    train_idx, val_idx = train_test_split(
        trainval_idx, test_size=inner_val, stratify=hate_labels[trainval_idx], random_state=args.seed)
    print(f"Split -> train {len(train_idx)} | val {len(val_idx)} | test {len(test_idx)}")

    with open(os.path.join(args.output_dir, "split.json"), "w") as f:
        json.dump({"train": train_idx.tolist(), "val": val_idx.tolist(), "test": test_idx.tolist()}, f)

    hate_w = get_class_weights(hate_labels[train_idx]).to(device)
    meme_w = get_class_weights(meme_labels[train_idx]).to(device)
    print(f"Hate weights {hate_w.tolist()} | Meme weights {meme_w.tolist()}")

    train_loader = build_train_loader(ds_aug, train_idx, hate_w, hate_labels, args)
    val_loader = build_eval_loader(ds_plain, val_idx, args)

    model = build_model(args, device)
    history, best = fit(model, train_loader, val_loader, device, args,
                        build_criterion(args, hate_w), build_criterion(args, meme_w),
                        os.path.join(args.output_dir, "best_model.pth"))
    pd.DataFrame(history).to_csv(os.path.join(args.output_dir, "history.csv"), index=False)
    print(f"\nDone. Best val Hate F1: {best:.4f}. Run evaluate.py for held-out test metrics.")


# ---------------------------------------------------------------------------
# Stratified K-fold CV (reports mean +/- std at threshold 0.5)
# ---------------------------------------------------------------------------
def train_cv(args, ds_plain, ds_aug, device):
    labels = ds_plain.get_labels()
    hate_labels, meme_labels = labels['hate'], labels['meme']
    n = min(50, len(ds_plain)) if args.fast_dev_run else len(ds_plain)
    all_idx = np.arange(n)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    rows = []

    # Resume: reload finished folds from cv_results.csv and skip them entirely.
    cv_results_path = os.path.join(args.output_dir, "cv_results.csv")
    done_folds = set()
    if args.resume and os.path.exists(cv_results_path):
        rows = pd.read_csv(cv_results_path).to_dict("records")
        done_folds = {int(r['fold']) for r in rows}
        print(f"Resume: folds already complete -> {sorted(done_folds)}")

    for k, (trainval_idx, test_idx) in enumerate(skf.split(all_idx, hate_labels[all_idx]), start=1):
        print(f"\n================= FOLD {k}/{args.folds} =================")
        if k in done_folds:
            print(f"Skipping fold {k} (already in cv_results.csv)")
            continue
        # Inner stratified val split for early stopping (never touches this fold's test).
        train_idx, val_idx = train_test_split(
            trainval_idx, test_size=args.val_ratio,
            stratify=hate_labels[trainval_idx], random_state=args.seed)
        print(f"train {len(train_idx)} | val {len(val_idx)} | test {len(test_idx)}")

        hate_w = get_class_weights(hate_labels[train_idx]).to(device)
        meme_w = get_class_weights(meme_labels[train_idx]).to(device)
        hate_crit, meme_crit = build_criterion(args, hate_w), build_criterion(args, meme_w)

        model = build_model(args, device)
        train_loader = build_train_loader(ds_aug, train_idx, hate_w, hate_labels, args)
        val_loader = build_eval_loader(ds_plain, val_idx, args)
        test_loader = build_eval_loader(ds_plain, test_idx, args)

        history, _ = fit(model, train_loader, val_loader, device, args, hate_crit, meme_crit,
                         os.path.join(args.output_dir, f"best_model_fold{k}.pth"))
        pd.DataFrame(history).to_csv(os.path.join(args.output_dir, f"history_fold{k}.csv"), index=False)

        # Held-out fold = test, scored at threshold 0.5.
        print(f"--- Fold {k} held-out test ---")
        _, (ht, hp), (mt, mp) = run_epoch(model, test_loader, device, hate_crit, meme_crit, args)
        hm = compute_metrics(ht, hp, task_name="Hate")
        mm = compute_metrics(mt, mp, task_name="Meme")
        rows.append({
            'fold': k,
            'hate_f1': hm['Hate_f1_macro'], 'hate_acc': hm['Hate_acc'],
            'hate_precision': hm['Hate_precision_macro'], 'hate_recall': hm['Hate_recall_macro'],
            'meme_f1': mm['Meme_f1_macro'], 'meme_acc': mm['Meme_acc'],
            'meme_precision': mm['Meme_precision_macro'], 'meme_recall': mm['Meme_recall_macro'],
        })
        # Persist progress after every fold so an interrupted run can resume at the next fold.
        pd.DataFrame(rows).to_csv(cv_results_path, index=False)

    df = pd.DataFrame(rows).sort_values("fold")
    df.to_csv(cv_results_path, index=False)

    metric_cols = [c for c in df.columns if c != 'fold']
    lines = [f"Stratified {args.folds}-fold CV @ threshold 0.5",
             f"text={args.text_model} | image={args.image_model} | fusion={args.fusion} | loss={args.loss}",
             ""]
    summary = {}
    for c in metric_cols:
        mean, std = df[c].mean(), df[c].std()
        summary[c] = {"mean": mean, "std": std}
        lines.append(f"{c:16s}: {mean:.4f} +/- {std:.4f}")
    with open(os.path.join(args.output_dir, "cv_summary.txt"), "w") as f:
        f.write("\n".join(lines))
    with open(os.path.join(args.output_dir, "cv_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("\n" + "\n".join(lines))


def main(args):
    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    print(f"Config -> text={args.text_model} | image={args.image_model} | fusion={args.fusion} "
          f"| loss={args.loss} | folds={args.folds}")
    os.makedirs(args.output_dir, exist_ok=True)
    save_config(args)

    ds_plain, ds_aug = load_datasets(args)
    if args.folds and args.folds > 1:
        train_cv(args, ds_plain, ds_aug, device)
    else:
        train_single(args, ds_plain, ds_aug, device)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    # Data / IO
    p.add_argument("--csv_path", type=str, default="data/dataset.csv")
    p.add_argument("--img_dir", type=str, default="data")
    p.add_argument("--output_dir", type=str, default="checkpoints")
    # Backbones + fusion (ablation knobs)
    p.add_argument("--text_model", type=str, default="csebuetnlp/banglabert")
    p.add_argument("--image_model", type=str, default="google/vit-base-patch16-224")
    p.add_argument("--fusion", type=str, default="concat", choices=list(FUSION_REGISTRY))
    p.add_argument("--proj_dim", type=int, default=768)
    # Optimisation
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-5, help="LR for pretrained backbones")
    p.add_argument("--head_lr", type=float, default=1e-4, help="LR for fusion + classifier heads")
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--amp", action="store_true", help="Mixed-precision training")
    # Imbalance handling
    p.add_argument("--loss", type=str, default="weighted_ce", choices=["weighted_ce", "focal"])
    p.add_argument("--focal_gamma", type=float, default=2.0)
    p.add_argument("--hate_loss_weight", type=float, default=1.0)
    p.add_argument("--sampler", action="store_true", help="WeightedRandomSampler oversampling")
    # Split / CV / misc
    p.add_argument("--folds", type=int, default=1, help="1 = single split; >=2 = stratified K-fold CV")
    p.add_argument("--val_ratio", type=float, default=0.15)
    p.add_argument("--test_ratio", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--fast_dev_run", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Resume from '<name>.last.pth' checkpoints in output_dir if present")

    main(p.parse_args())
