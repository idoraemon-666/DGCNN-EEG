#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgcnn_sn_input.cache import sn_cache_name
from src.dgcnn_sn_input.model_sn import DGCNNInputSN
from src.dgcnn_competition.train_utils import configure_torch_runtime, get_device, save_json, seed_everything, train_one_model


def load_cache(path: Path):
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def main():
    parser = argparse.ArgumentParser(description="5-fold cross-subject CV for DGCNN + input-level stratified normalization.")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--stride-sec", type=float, default=10.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--k-adj", type=int, default=5)
    parser.add_argument("--graph-out", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=4)
    args = parser.parse_args()

    configure_torch_runtime(args.num_threads)
    seed_everything(args.seed)
    root = Path(args.root).resolve()
    cache = sn_cache_name(args.window_sec, args.stride_sec)
    train_cache = root / "data" / "features_sn_input" / f"train_{cache}.npz"
    if not train_cache.exists():
        raise FileNotFoundError(
            f"SN-input feature cache not found: {train_cache}. Run scripts/04_build_features_sn_input.py first."
        )

    d = load_cache(train_cache)
    X, y = d["X"].astype(np.float32), d["y"].astype(np.int64)
    subject_id = d["subject_id"].astype(str)
    group = d["group"].astype(str)
    trial_id = d["trial_id"].astype(int)

    subjects = np.array(sorted(np.unique(subject_id)))
    subj_group = np.array([group[subject_id == s][0] for s in subjects])
    print(f"Experiment: DGCNN + input-level stratified subject z-score normalization", flush=True)
    print(f"X={X.shape}, y={y.shape}, subjects={len(subjects)}, device={get_device()}", flush=True)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_metrics = []
    ckpt_dir = root / "outputs" / "checkpoints_sn_input"
    metric_dir = root / "outputs" / "metrics_sn_input"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    for fold, (subj_train_idx, subj_val_idx) in enumerate(skf.split(subjects, subj_group), start=1):
        train_subjects = set(subjects[subj_train_idx])
        val_subjects = set(subjects[subj_val_idx])
        train_mask = np.array([s in train_subjects for s in subject_id])
        val_mask = np.array([s in val_subjects for s in subject_id])
        print("\n" + "=" * 80)
        print(f"Fold {fold}/{args.folds}")
        print(f"Train subjects: {len(train_subjects)} | Val subjects: {len(val_subjects)}")
        print(f"Val subject groups: {pd.Series([group[subject_id == s][0] for s in val_subjects]).value_counts().to_dict()}")

        model = DGCNNInputSN(
            num_nodes=X.shape[1],
            num_features=X.shape[2],
            k_adj=args.k_adj,
            graph_out=args.graph_out,
            n_classes=2,
            dropout=args.dropout,
        )
        val_meta = {
            "subject_id": subject_id[val_mask],
            "trial_id": trial_id[val_mask],
            "group": group[val_mask],
        }
        model, best = train_one_model(
            model,
            X[train_mask],
            y[train_mask],
            X[val_mask],
            y[val_mask],
            val_meta=val_meta,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            device=get_device(),
            log_prefix=f"[SN-input fold {fold}] ",
        )
        best = best or {}
        best["fold"] = fold
        best["experiment"] = "dgcnn_sn_input_zscore"
        best["train_subjects"] = sorted(list(train_subjects))
        best["val_subjects"] = sorted(list(val_subjects))
        fold_metrics.append(best)
        ckpt_path = ckpt_dir / f"dgcnn_sn_input_cv_fold{fold}_{cache}_k{args.k_adj}_g{args.graph_out}_seed{args.seed}.pt"
        torch.save({"model_state": model.state_dict(), "args": vars(args), "metrics": best}, ckpt_path)
        print(f"Saved SN-input fold checkpoint: {ckpt_path}", flush=True)

    rows = []
    for m in fold_metrics:
        row = {k: v for k, v in m.items() if not isinstance(v, (list, dict, str))}
        if isinstance(m.get("trial_acc_by_group"), dict):
            for g, v in m["trial_acc_by_group"].items():
                row[f"trial_acc_group_{g}"] = v
        rows.append(row)
    df = pd.DataFrame(rows)
    tag = f"{cache}_k{args.k_adj}_g{args.graph_out}_e{args.epochs}_seed{args.seed}"
    csv_path = metric_dir / f"cv_metrics_dgcnn_sn_input_{tag}.csv"
    json_path = metric_dir / f"cv_metrics_dgcnn_sn_input_{tag}.json"
    df.to_csv(csv_path, index=False)
    save_json({"args": vars(args), "cache": cache, "fold_metrics": fold_metrics, "mean": df.mean(numeric_only=True).to_dict()}, json_path)
    print("\n==== SN-input CV summary ====")
    print(df)
    print("\nMean metrics:")
    print(df.mean(numeric_only=True))
    print(f"Saved metrics:\n  {csv_path}\n  {json_path}")


if __name__ == "__main__":
    main()
