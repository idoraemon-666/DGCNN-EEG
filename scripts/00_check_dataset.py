#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.dgcnn_competition.data_io import get_data_dirs, inspect_mat, list_mat_files, mat_info_to_dict, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--max-preview", type=int, default=3)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    dep_dir, hc_dir, test_dir = get_data_dirs(root)
    print(f"root     : {root}")
    print(f"DEP dir  : {dep_dir}")
    print(f"HC dir   : {hc_dir}")
    print(f"test dir : {test_dir}")

    dep_files = list_mat_files(dep_dir)
    hc_files = list_mat_files(hc_dir)
    test_files = list_mat_files(test_dir)
    print("\n==== file counts ====")
    print(f"DEP  : {len(dep_files)}")
    print(f"HC   : {len(hc_files)}")
    print(f"test : {len(test_files)}")

    report = {"root": str(root), "counts": {"DEP": len(dep_files), "HC": len(hc_files), "test": len(test_files)}, "preview": []}
    print("\n==== preview mat keys/shapes ====")
    for group, files in [("DEP", dep_files), ("HC", hc_files), ("test", test_files)]:
        for path in files[: args.max_preview]:
            info = inspect_mat(path)
            print(f"[{group}] {path.name} | kind={info.kind} | keys={info.keys}")
            d = mat_info_to_dict(info)
            d["group"] = group
            report["preview"].append(d)

    out = root / "outputs" / "metrics" / "dataset_check.json"
    save_json(report, out)
    print(f"\nSaved report to: {out}")


if __name__ == "__main__":
    main()
