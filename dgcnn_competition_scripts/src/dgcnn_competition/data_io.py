from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import h5py
import numpy as np
from scipy.io import loadmat


TRAIN_KEYS = ("EEG_data_neu", "EEG_data_pos")
TEST_KEY = "test_eeg_c"


@dataclass(frozen=True)
class MatInfo:
    path: str
    kind: str
    keys: Dict[str, Tuple[int, ...]]


def _to_numpy_from_h5(obj) -> np.ndarray:
    arr = np.array(obj)
    # MATLAB v7.3 numeric matrices are often read transposed by h5py.
    return arr


def load_mat_any(path: str | Path) -> Dict[str, np.ndarray]:
    """Load MATLAB .mat file with scipy first and h5py fallback for v7.3 files."""
    path = Path(path)
    try:
        raw = loadmat(path)
        return {k: np.asarray(v) for k, v in raw.items() if not k.startswith("__")}
    except NotImplementedError:
        pass
    except ValueError as exc:
        # scipy raises ValueError for some v7.3 files.
        if "Unknown mat file type" not in str(exc):
            raise
    except Exception as exc:
        msg = str(exc).lower()
        if "hdf" not in msg and "v7.3" not in msg and "unknown mat" not in msg:
            raise

    out: Dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as f:
        for key in f.keys():
            obj = f[key]
            if isinstance(obj, h5py.Dataset):
                out[key] = _to_numpy_from_h5(obj)
    return out


def ensure_ch_first(data: np.ndarray, n_channels: int = 30) -> np.ndarray:
    """Return EEG array in shape (channels, samples)."""
    x = np.asarray(data)
    x = np.squeeze(x)
    if x.ndim != 2:
        raise ValueError(f"EEG array must be 2D, got shape {x.shape}")
    if x.shape[0] == n_channels:
        return x.astype(np.float32, copy=False)
    if x.shape[1] == n_channels:
        return x.T.astype(np.float32, copy=False)
    raise ValueError(f"Cannot infer channel axis for shape {x.shape}; expected one axis to be {n_channels}")


def load_train_subject(path: str | Path, n_channels: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """Load one training subject.

    Returns:
        neu: (30, 50000) normally
        pos: (30, 50000) normally
    """
    mat = load_mat_any(path)
    missing = [k for k in TRAIN_KEYS if k not in mat]
    if missing:
        raise KeyError(f"{path} missing keys {missing}; available keys={list(mat.keys())}")
    neu = ensure_ch_first(mat["EEG_data_neu"], n_channels=n_channels)
    pos = ensure_ch_first(mat["EEG_data_pos"], n_channels=n_channels)
    return neu, pos


def load_test_subject(path: str | Path, n_channels: int = 30) -> np.ndarray:
    mat = load_mat_any(path)
    if TEST_KEY not in mat:
        raise KeyError(f"{path} missing key {TEST_KEY}; available keys={list(mat.keys())}")
    return ensure_ch_first(mat[TEST_KEY], n_channels=n_channels)


def get_raw_base(root: str | Path) -> Path:
    root = Path(root).resolve()
    candidates = [root / "data" / "raw", root / "raw"]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Cannot find raw data folder. Tried: {', '.join(str(c) for c in candidates)}"
    )


def get_data_dirs(root: str | Path) -> Tuple[Path, Path, Path]:
    """Support both data/raw/DEP, data/raw/HC, data/raw/test and data/raw/train/DEP."""
    raw = get_raw_base(root)
    if (raw / "train" / "DEP").exists() or (raw / "train" / "HC").exists():
        dep_dir = raw / "train" / "DEP"
        hc_dir = raw / "train" / "HC"
    else:
        dep_dir = raw / "DEP"
        hc_dir = raw / "HC"
    test_dir = raw / "test"
    for d in [dep_dir, hc_dir, test_dir]:
        if not d.exists():
            raise FileNotFoundError(f"Expected folder not found: {d}")
    return dep_dir, hc_dir, test_dir


def list_mat_files(folder: str | Path) -> List[Path]:
    return sorted(Path(folder).glob("*.mat"), key=lambda p: p.name)


def subject_id_from_path(path: str | Path) -> str:
    return Path(path).stem


def split_train_trials(eeg: np.ndarray, n_trials: int = 4) -> List[np.ndarray]:
    """Split train class data into 4 trials. Input is (channels, samples)."""
    if eeg.shape[1] % n_trials != 0:
        raise ValueError(f"Train EEG samples {eeg.shape[1]} not divisible by n_trials={n_trials}")
    trial_len = eeg.shape[1] // n_trials
    return [eeg[:, i * trial_len : (i + 1) * trial_len] for i in range(n_trials)]


def split_test_trials(eeg: np.ndarray, n_trials: int = 8) -> List[np.ndarray]:
    """Split test subject data into 8 trials. Input is (channels, samples)."""
    if eeg.shape[1] % n_trials != 0:
        raise ValueError(f"Test EEG samples {eeg.shape[1]} not divisible by n_trials={n_trials}")
    trial_len = eeg.shape[1] // n_trials
    return [eeg[:, i * trial_len : (i + 1) * trial_len] for i in range(n_trials)]


def inspect_mat(path: str | Path) -> MatInfo:
    mat = load_mat_any(path)
    keys = {k: tuple(np.asarray(v).shape) for k, v in mat.items()}
    kind = "unknown"
    if all(k in mat for k in TRAIN_KEYS):
        kind = "train"
    elif TEST_KEY in mat:
        kind = "test"
    return MatInfo(path=str(path), kind=kind, keys=keys)


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def mat_info_to_dict(info: MatInfo) -> dict:
    return asdict(info)
