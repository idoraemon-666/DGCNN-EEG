#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgcnn_sn_input.cache import sn_cache_name
from src.dgcnn_sn_input.model_sn import DGCNNInputSN
from src.dgcnn_competition.train_utils import (
    configure_torch_runtime,
    evaluate_window_and_trial,
    get_device,
    predict_proba,
    save_json,
    seed_everything,
    train_one_model,
)


def load_cache(path: Path) -> Dict[str, np.ndarray]:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def parse_configs(text: str) -> List[Tuple[int, int]]:
    """Parse config string like '5:128,7:128,5:256' or 'k5g128,k7g128'."""
    out: List[Tuple[int, int]] = []
    for item in text.split(','):
        item = item.strip()
        if not item:
            continue
        if ':' in item:
            k, g = item.split(':', 1)
            out.append((int(k), int(g)))
        else:
            m = re.fullmatch(r"k?(\d+)[_\-:]*g?(\d+)", item)
            if not m:
                raise ValueError(f"Cannot parse config: {item!r}. Use format like 5:128,7:128,5:256")
            out.append((int(m.group(1)), int(m.group(2))))
    if not out:
        raise ValueError("No configs parsed.")
    return out


def config_tag(configs: List[Tuple[int, int]]) -> str:
    return "__".join([f"k{k}_g{g}" for k, g in configs])


def flatten_metrics(metrics: Dict) -> Dict:
    row = {k: v for k, v in metrics.items() if isinstance(v, (int, float, np.integer, np.floating)) or v is None}
    if isinstance(metrics.get("trial_acc_by_group"), dict):
        for group_name, value in metrics["trial_acc_by_group"].items():
            row[f"trial_acc_group_{group_name}"] = value
    return row


def make_trial_oof(
    y_true: np.ndarray,
    probs_by_name: Dict[str, np.ndarray],
    subject_id: np.ndarray,
    trial_id: np.ndarray,
    group: np.ndarray,
    fold: int,
) -> pd.DataFrame:
    df = pd.DataFrame({
        "subject_id": subject_id.astype(str),
        "trial_id": trial_id.astype(int),
        "group": group.astype(str),
        "y": y_true.astype(int),
        "fold": int(fold),
    })
    for name, prob in probs_by_name.items():
        df[f"prob_{name}"] = prob[:, 1]
    agg_spec = {
        "group": ("group", "first"),
        "y": ("y", "first"),
        "fold": ("fold", "first"),
    }
    for name in probs_by_name:
        agg_spec[f"prob_{name}"] = (f"prob_{name}", "mean")
    trial = df.groupby(["subject_id", "trial_id"], as_index=False).agg(**agg_spec)
    if "prob_ensemble" in trial.columns:
        trial["pred_ensemble"] = (trial["prob_ensemble"] >= 0.5).astype(int)
    return trial.sort_values(["fold", "subject_id", "trial_id"], kind="stable").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CV-level probability average ensemble for SN-input DGCNN checkpoints. "
                    "By default it only loads existing checkpoints and does not train or overwrite them."
    )
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--stride-sec", type=float, default=10.0)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=120, help="Only used if --train-missing is set.")
    parser.add_argument("--patience", type=int, default=25, help="Only used if --train-missing is set.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3, help="Only used if --train-missing is set.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Only used if --train-missing is set.")
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--configs", type=str, default="5:128,7:128,5:256",
                        help="Ensemble configs. Format: 'k_adj:graph_out,k_adj:graph_out', e.g. 5:128,7:128,5:256")
    parser.add_argument("--weights", type=str, default="",
                        help="Optional comma-separated ensemble weights, e.g. 1,1,1. Default: equal weights.")
    parser.add_argument("--train-missing", action="store_true",
                        help="Train a missing fold checkpoint. Default is false, so existing results are never overwritten.")
    parser.add_argument("--allow-overwrite", action="store_true",
                        help="Allow overwriting this script's ensemble metric files. Default creates timestamped files.")
    args = parser.parse_args()

    configure_torch_runtime(args.num_threads)
    seed_everything(args.seed)
    root = Path(args.root).resolve()
    device = get_device()
    cache = sn_cache_name(args.window_sec, args.stride_sec)
    configs = parse_configs(args.configs)
    cfg_tag = config_tag(configs)

    if args.weights.strip():
        weights = np.array([float(x) for x in args.weights.split(',')], dtype=np.float64)
        if len(weights) != len(configs):
            raise ValueError(f"Number of weights ({len(weights)}) must match configs ({len(configs)}).")
    else:
        weights = np.ones(len(configs), dtype=np.float64)
    weights = weights / weights.sum()

    train_cache = root / "data" / "features_sn_input" / f"train_{cache}.npz"
    if not train_cache.exists():
        raise FileNotFoundError(f"SN-input feature cache not found: {train_cache}. Run scripts/04_build_features_sn_input.py first.")

    d = load_cache(train_cache)
    X = d["X"].astype(np.float32)
    y = d["y"].astype(np.int64)
    subject_id = d["subject_id"].astype(str)
    group = d["group"].astype(str)
    trial_id = d["trial_id"].astype(int)

    subjects = np.array(sorted(np.unique(subject_id)))
    subj_group = np.array([group[subject_id == s][0] for s in subjects])

    print("Experiment: CV probability average ensemble for SN-input DGCNN", flush=True)
    print(f"Cache: {cache}", flush=True)
    print(f"Configs: {configs}", flush=True)
    print(f"Weights: {weights.tolist()}", flush=True)
    print(f"X={X.shape}, y={y.shape}, subjects={len(subjects)}, device={device}", flush=True)

    ckpt_dir = root / "outputs" / "checkpoints_sn_input"
    out_dir = root / "outputs" / "ensembles_sn_input"
    out_dir.mkdir(parents=True, exist_ok=True)

    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    fold_rows: List[Dict] = []
    individual_rows: List[Dict] = []
    all_oof_trials: List[pd.DataFrame] = []

    for fold, (subj_train_idx, subj_val_idx) in enumerate(skf.split(subjects, subj_group), start=1):
        train_subjects = set(subjects[subj_train_idx])
        val_subjects = set(subjects[subj_val_idx])
        train_mask = np.array([s in train_subjects for s in subject_id])
        val_mask = np.array([s in val_subjects for s in subject_id])
        val_meta = {
            "subject_id": subject_id[val_mask],
            "trial_id": trial_id[val_mask],
            "group": group[val_mask],
        }

        print("\n" + "=" * 80, flush=True)
        print(f"Fold {fold}/{args.folds} | train_subjects={len(train_subjects)} | val_subjects={len(val_subjects)}", flush=True)
        print(f"Val groups: {pd.Series([group[subject_id == s][0] for s in val_subjects]).value_counts().to_dict()}", flush=True)

        probs: List[np.ndarray] = []
        probs_by_name: Dict[str, np.ndarray] = {}

        for cfg_idx, (k_adj, graph_out) in enumerate(configs):
            name = f"k{k_adj}_g{graph_out}"
            ckpt_path = ckpt_dir / f"dgcnn_sn_input_cv_fold{fold}_{cache}_k{k_adj}_g{graph_out}_seed{args.seed}.pt"
            model = DGCNNInputSN(
                num_nodes=X.shape[1],
                num_features=X.shape[2],
                k_adj=k_adj,
                graph_out=graph_out,
                n_classes=2,
                dropout=args.dropout,
            )

            if ckpt_path.exists():
                print(f"[{name}] Loading checkpoint: {ckpt_path}", flush=True)
                ckpt = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(ckpt["model_state"])
            else:
                if not args.train_missing:
                    raise FileNotFoundError(
                        f"Missing checkpoint: {ckpt_path}\n"
                        f"Run scripts/05_train_cv_sn_input.py for this config/seed first, or rerun this script with --train-missing."
                    )
                print(f"[{name}] Missing checkpoint; training because --train-missing is set.", flush=True)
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
                    device=device,
                    log_prefix=f"[ensemble {name} fold {fold}] ",
                )
                torch.save({"model_state": model.state_dict(), "args": vars(args), "metrics": best}, ckpt_path)
                print(f"[{name}] Saved checkpoint: {ckpt_path}", flush=True)

            model.to(device)
            prob = predict_proba(model, X[val_mask], batch_size=max(args.batch_size * 2, 128), device=device)
            probs.append(prob)
            probs_by_name[name] = prob

            indiv_metrics = evaluate_window_and_trial(
                y[val_mask], prob, subject_id=val_meta["subject_id"], trial_id=val_meta["trial_id"], group=val_meta["group"]
            )
            indiv_row = flatten_metrics(indiv_metrics)
            indiv_row.update({"fold": fold, "model": name, "k_adj": k_adj, "graph_out": graph_out, "seed": args.seed})
            individual_rows.append(indiv_row)
            print(f"[{name}] trial_acc={indiv_metrics['trial_acc']:.4f} | trial_auc={indiv_metrics.get('trial_auc')}", flush=True)

        prob_stack = np.stack(probs, axis=0)  # M, N, C
        ens_prob = np.tensordot(weights, prob_stack, axes=(0, 0))
        probs_by_name["ensemble"] = ens_prob

        metrics = evaluate_window_and_trial(
            y[val_mask], ens_prob, subject_id=val_meta["subject_id"], trial_id=val_meta["trial_id"], group=val_meta["group"]
        )
        row = flatten_metrics(metrics)
        row.update({"fold": fold, "seed": args.seed, "configs": cfg_tag})
        fold_rows.append(row)
        all_oof_trials.append(make_trial_oof(y[val_mask], probs_by_name, val_meta["subject_id"], val_meta["trial_id"], val_meta["group"], fold))

        print(f"[ENSEMBLE] trial_acc={metrics['trial_acc']:.4f} | trial_auc={metrics.get('trial_auc')} | "
              f"class0={metrics.get('trial_acc_class_0')} | class1={metrics.get('trial_acc_class_1')} | "
              f"groups={metrics.get('trial_acc_by_group')}", flush=True)

    df = pd.DataFrame(fold_rows)
    indiv_df = pd.DataFrame(individual_rows)
    oof_df = pd.concat(all_oof_trials, ignore_index=True)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    base_name = f"ensemble_cv_sn_input_{cache}_{cfg_tag}_seed{args.seed}"
    if args.allow_overwrite:
        metrics_path = out_dir / f"metrics_{base_name}.csv"
        individual_path = out_dir / f"individual_metrics_{base_name}.csv"
        oof_path = out_dir / f"oof_trial_probs_{base_name}.csv"
        json_path = out_dir / f"summary_{base_name}.json"
    else:
        metrics_path = out_dir / f"metrics_{base_name}_{timestamp}.csv"
        individual_path = out_dir / f"individual_metrics_{base_name}_{timestamp}.csv"
        oof_path = out_dir / f"oof_trial_probs_{base_name}_{timestamp}.csv"
        json_path = out_dir / f"summary_{base_name}_{timestamp}.json"

    df.to_csv(metrics_path, index=False)
    indiv_df.to_csv(individual_path, index=False)
    oof_df.to_csv(oof_path, index=False)
    summary = {
        "args": vars(args),
        "cache": cache,
        "configs": [{"k_adj": k, "graph_out": g} for k, g in configs],
        "weights": weights.tolist(),
        "mean": df.mean(numeric_only=True).to_dict(),
        "std": df.std(numeric_only=True).to_dict(),
    }
    save_json(summary, json_path)

    print("\n==== Ensemble CV summary ====")
    print(df)
    print("\nMean metrics:")
    print(df.mean(numeric_only=True))
    print("\nStd metrics:")
    print(df.std(numeric_only=True))
    print("\nSaved:")
    print(f"  {metrics_path}")
    print(f"  {individual_path}")
    print(f"  {oof_path}")
    print(f"  {json_path}")


if __name__ == "__main__":
    main()
