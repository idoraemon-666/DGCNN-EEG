#!/usr/bin/env python
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize SN-input DGCNN ensemble CV metric CSV files across seeds.")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--pattern", type=str, default="metrics_ensemble_cv_sn_input_*.csv")
    parser.add_argument("--contains", type=str, default="", help="Optional substring filter for filenames, e.g. k5_g128__k7_g128__k5_g256")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    out_dir = root / "outputs" / "ensembles_sn_input"
    files = sorted(out_dir.glob(args.pattern))
    if args.contains:
        files = [p for p in files if args.contains in p.name]

    if not files:
        raise FileNotFoundError(f"No files found in {out_dir} with pattern={args.pattern!r}, contains={args.contains!r}")

    rows = []
    for p in files:
        df = pd.read_csv(p)
        mean = df.mean(numeric_only=True).to_dict()
        sm = re.search(r"seed(\d+)", p.name)
        mean["seed"] = int(sm.group(1)) if sm else None
        mean["file"] = p.name
        rows.append(mean)

    summary = pd.DataFrame(rows).sort_values(["seed", "file"], na_position="last")
    metric_cols = [
        "trial_acc",
        "trial_auc",
        "trial_acc_class_0",
        "trial_acc_class_1",
        "trial_acc_group_DEP",
        "trial_acc_group_HC",
        "window_acc",
        "window_auc",
    ]
    metric_cols = [c for c in metric_cols if c in summary.columns]

    print("Files:")
    for p in files:
        print(" ", p)

    print("\nPer-file / per-seed means:")
    print(summary[["seed"] + metric_cols + ["file"]].to_string(index=False))

    print("\nMean across files/seeds:")
    print(summary[metric_cols].mean().to_string())

    print("\nStd across files/seeds:")
    print(summary[metric_cols].std().to_string())


if __name__ == "__main__":
    main()
