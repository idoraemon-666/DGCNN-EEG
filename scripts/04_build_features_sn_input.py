#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgcnn_competition.features import FeatureConfig, build_test_features, build_train_features
from src.dgcnn_competition.data_io import save_json

from src.dgcnn_sn_input.cache import sn_cache_name


def main():
    parser = argparse.ArgumentParser(
        description="Build DE features with input-level subject stratified z-score normalization."
    )
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--fs", type=int, default=250)
    parser.add_argument("--window-sec", type=float, default=10.0)
    parser.add_argument("--stride-sec", type=float, default=10.0)
    parser.add_argument("--overwrite-sn", action="store_true", help="Overwrite only SN-input caches if they already exist.")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    cfg = FeatureConfig(
        fs=args.fs,
        window_sec=args.window_sec,
        stride_sec=args.stride_sec,
        norm="subject_zscore",
    )
    out_dir = root / "data" / "features_sn_input"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = sn_cache_name(args.window_sec, args.stride_sec)
    train_out = out_dir / f"train_{cache}.npz"
    test_out = out_dir / f"test_{cache}.npz"

    if (train_out.exists() or test_out.exists()) and not args.overwrite_sn:
        print("SN-input feature cache already exists; nothing was overwritten.")
        print(f"  {train_out}")
        print(f"  {test_out}")
        print("Use --overwrite-sn only if you intentionally want to rebuild these SN-input caches.")
        return

    print("Building train DE features with subject-level stratified z-score normalization...", flush=True)
    X, y, meta = build_train_features(root, cfg)
    np.savez_compressed(train_out, X=X, y=y, **meta)
    print(f"Saved: {train_out}")
    print(f"Train X shape: {X.shape}, y shape: {y.shape}")
    print(f"Train label counts: 0={(y == 0).sum()}, 1={(y == 1).sum()}")
    print(f"Train subjects: {len(np.unique(meta['subject_id']))}")
    print(f"Train groups: {dict(zip(*np.unique(meta['group'], return_counts=True)))}")

    print("\nBuilding test DE features with test-user-level stratified z-score normalization...", flush=True)
    X_test, meta_test = build_test_features(root, cfg)
    np.savez_compressed(test_out, X=X_test, **meta_test)
    print(f"Saved: {test_out}")
    print(f"Test X shape: {X_test.shape}")
    print(f"Test users: {len(np.unique(meta_test['user_id']))}")

    report = {
        "feature": "DE",
        "normalization_experiment": "input_level_stratified_subject_zscore",
        "note": "Each train subject/test user is normalized separately over its own windows with mean/std shape 1xchannelsxbands.",
        "fs": args.fs,
        "window_sec": args.window_sec,
        "stride_sec": args.stride_sec,
        "train_cache": str(train_out),
        "test_cache": str(test_out),
        "train_shape": list(X.shape),
        "test_shape": list(X_test.shape),
        "n_train_subjects": int(len(np.unique(meta["subject_id"]))),
        "n_test_users": int(len(np.unique(meta_test["user_id"]))),
    }
    metric_dir = root / "outputs" / "metrics_sn_input"
    metric_dir.mkdir(parents=True, exist_ok=True)
    save_json(report, metric_dir / f"feature_report_{cache}.json")


if __name__ == "__main__":
    main()
