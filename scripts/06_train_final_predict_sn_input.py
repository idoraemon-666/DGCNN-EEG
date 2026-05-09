#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgcnn_sn_input.cache import sn_cache_name
from src.dgcnn_sn_input.model_sn import DGCNNInputSN
from src.dgcnn_competition.train_utils import (
    aggregate_test_trials,
    configure_torch_runtime,
    get_device,
    predict_proba,
    save_json,
    seed_everything,
    train_one_model,
)


def load_cache(path: Path):
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def main():
    parser = argparse.ArgumentParser(description="Train final DGCNN + input-level stratified normalization and predict test set.")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--stride-sec", type=float, default=10.0)
    parser.add_argument("--epochs", type=int, default=120)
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
    test_cache = root / "data" / "features_sn_input" / f"test_{cache}.npz"
    if not train_cache.exists() or not test_cache.exists():
        raise FileNotFoundError(
            "SN-input feature cache missing. Run scripts/04_build_features_sn_input.py first.\n"
            f"{train_cache}\n{test_cache}"
        )

    train = load_cache(train_cache)
    test = load_cache(test_cache)
    X, y = train["X"].astype(np.float32), train["y"].astype(np.int64)
    X_test = test["X"].astype(np.float32)
    user_id = test["user_id"].astype(str)
    trial_id = test["trial_id"].astype(int)

    print("Experiment: final DGCNN + input-level stratified subject z-score normalization", flush=True)
    print(f"Train X={X.shape}, y={y.shape}; Test X={X_test.shape}; device={get_device()}", flush=True)

    model = DGCNNInputSN(
        num_nodes=X.shape[1],
        num_features=X.shape[2],
        k_adj=args.k_adj,
        graph_out=args.graph_out,
        n_classes=2,
        dropout=args.dropout,
    )
    model, train_metrics = train_one_model(
        model,
        X,
        y,
        X_val=None,
        y_val=None,
        val_meta=None,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=0,
        device=get_device(),
        log_prefix="[SN-input final] ",
    )

    ckpt_dir = root / "outputs" / "checkpoints_sn_input"
    sub_dir = root / "outputs" / "submissions_sn_input"
    metric_dir = root / "outputs" / "metrics_sn_input"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    sub_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    tag = f"{cache}_k{args.k_adj}_g{args.graph_out}_e{args.epochs}_seed{args.seed}"
    ckpt_path = ckpt_dir / f"dgcnn_sn_input_final_{tag}.pt"
    if ckpt_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing checkpoint: {ckpt_path}")
    torch.save({"model_state": model.state_dict(), "args": vars(args), "train_metrics": train_metrics}, ckpt_path)
    print(f"Saved final SN-input checkpoint: {ckpt_path}", flush=True)

    print("Predicting test windows and aggregating trials...", flush=True)
    prob = predict_proba(model, X_test, batch_size=max(args.batch_size * 2, 128), device=get_device())
    pred_trial = aggregate_test_trials(prob, user_id=user_id, trial_id=trial_id)
    strict = pred_trial[["user_id", "trial_id", "Emotion_label"]].copy()

    out_xlsx = sub_dir / f"submission_dgcnn_sn_input_{tag}.xlsx"
    out_csv = sub_dir / f"submission_dgcnn_sn_input_{tag}.csv"
    out_prob_xlsx = sub_dir / f"submission_dgcnn_sn_input_{tag}_with_prob.xlsx"
    out_prob_csv = sub_dir / f"submission_dgcnn_sn_input_{tag}_with_prob.csv"
    for p in [out_xlsx, out_csv, out_prob_xlsx, out_prob_csv]:
        if p.exists():
            raise FileExistsError(f"Refusing to overwrite existing output: {p}")

    strict.to_excel(out_xlsx, index=False)
    strict.to_csv(out_csv, index=False)
    pred_trial[["user_id", "trial_id", "prob", "Emotion_label"]].to_excel(out_prob_xlsx, index=False)
    pred_trial.to_csv(out_prob_csv, index=False)

    save_json(
        {"args": vars(args), "cache": cache, "checkpoint": str(ckpt_path), "train_metrics": train_metrics},
        metric_dir / f"final_train_dgcnn_sn_input_{tag}.json",
    )

    print("\n==== SN-input submission preview ====")
    print(strict.head(20), flush=True)
    print("\nClass distribution:")
    print(strict["Emotion_label"].value_counts().sort_index(), flush=True)
    print(f"\nSaved submission files:\n  {out_xlsx}\n  {out_csv}\n  {out_prob_xlsx}\n  {out_prob_csv}", flush=True)


if __name__ == "__main__":
    main()
