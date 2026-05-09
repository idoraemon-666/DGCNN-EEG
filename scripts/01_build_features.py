#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgcnn_competition.features import FeatureConfig, build_test_features, build_train_features, feature_cache_name
from src.dgcnn_competition.data_io import save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--fs", type=int, default=250)
    parser.add_argument("--window-sec", type=float, default=5.0)
    parser.add_argument("--stride-sec", type=float, default=5.0)
    parser.add_argument("--norm", type=str, default="subject_minmax", choices=["none", "subject_minmax", "subject_zscore"])
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    cfg = FeatureConfig(fs=args.fs, window_sec=args.window_sec, stride_sec=args.stride_sec, norm=args.norm)
    out_dir = root / "data" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = feature_cache_name(args.window_sec, args.stride_sec, args.norm)
    train_out = out_dir / f"train_{cache}.npz"
    test_out = out_dir / f"test_{cache}.npz"

    if train_out.exists() and test_out.exists() and not args.overwrite:
        print(f"Feature caches already exist:\n  {train_out}\n  {test_out}")
        print("Use --overwrite to rebuild.")
        return

    print("Building train features...", flush=True)
    X, y, meta = build_train_features(root, cfg)
    np.savez_compressed(train_out, X=X, y=y, **meta)
    print(f"Saved: {train_out}")
    print(f"Train X shape: {X.shape}, y shape: {y.shape}")
    print(f"Train label counts: 0={(y==0).sum()}, 1={(y==1).sum()}")
    print(f"Train subjects: {len(np.unique(meta['subject_id']))}")

    print("\nBuilding test features...", flush=True)
    X_test, meta_test = build_test_features(root, cfg)
    np.savez_compressed(test_out, X=X_test, **meta_test)
    print(f"Saved: {test_out}")
    print(f"Test X shape: {X_test.shape}")
    print(f"Test users: {len(np.unique(meta_test['user_id']))}")

    report = {
        "feature": "DE",
        "fs": args.fs,
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec,
        "norm": args.norm,
        "train_cache": str(train_out),
        "test_cache": str(test_out),
        "train_shape": list(X.shape),
        "test_shape": list(X_test.shape),
        "n_train_subjects": int(len(np.unique(meta["subject_id"]))),
        "n_test_users": int(len(np.unique(meta_test["user_id"]))),
    }
    save_json(report, root / "outputs" / "metrics" / f"feature_report_{cache}.json")


if __name__ == "__main__":
    main()
