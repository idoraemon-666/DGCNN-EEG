from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from scipy.signal import sosfiltfilt, butter

from .data_io import (
    get_data_dirs,
    list_mat_files,
    load_test_subject,
    load_train_subject,
    split_test_trials,
    split_train_trials,
    subject_id_from_path,
)


DEFAULT_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("delta", 1.0, 3.0),
    ("theta", 4.0, 7.0),
    ("alpha", 8.0, 13.0),
    ("beta", 14.0, 30.0),
    ("gamma", 31.0, 50.0),
)


@dataclass(frozen=True)
class FeatureConfig:
    fs: int = 250
    window_sec: float = 5.0
    stride_sec: float = 5.0
    n_channels: int = 30
    norm: str = "subject_minmax"  # none | subject_minmax | subject_zscore
    eps: float = 1e-6


def make_windows(trial: np.ndarray, fs: int, window_sec: float, stride_sec: float) -> List[Tuple[int, np.ndarray]]:
    """Return list of (start_sample, window) for one trial in shape (channels, samples)."""
    win = int(round(window_sec * fs))
    stride = int(round(stride_sec * fs))
    if win <= 0 or stride <= 0:
        raise ValueError("window_sec and stride_sec must be positive")
    n = trial.shape[1]
    if n < win:
        # If user chooses a window longer than test trial length, use the whole trial once.
        return [(0, trial)]
    windows = []
    for start in range(0, n - win + 1, stride):
        windows.append((start, trial[:, start : start + win]))
    if not windows:
        windows.append((0, trial[:, :win]))
    return windows


def _bandpass_sos(low: float, high: float, fs: int, order: int = 4):
    nyq = fs / 2.0
    low = max(float(low), 0.001)
    high = min(float(high), nyq - 0.001)
    if not (0 < low < high < nyq):
        raise ValueError(f"Invalid band ({low}, {high}) for fs={fs}")
    return butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")


def de_features(window: np.ndarray, fs: int, bands: Sequence[Tuple[str, float, float]] = DEFAULT_BANDS) -> np.ndarray:
    """Extract DE features for one window.

    Args:
        window: EEG window, shape (channels, samples)
    Returns:
        features: shape (channels, n_bands)
    """
    x = np.asarray(window, dtype=np.float32)
    feats = []
    for _, low, high in bands:
        sos = _bandpass_sos(low, high, fs)
        # Filter along time axis. Fallback to unfiltered variance if filtfilt length issue occurs.
        try:
            bx = sosfiltfilt(sos, x, axis=1).astype(np.float32, copy=False)
        except ValueError:
            bx = x
        var = np.var(bx, axis=1, ddof=1)
        var = np.maximum(var, 1e-12)
        de = 0.5 * np.log(2.0 * np.pi * np.e * var)
        feats.append(de.astype(np.float32))
    return np.stack(feats, axis=1).astype(np.float32)


def normalize_subject_features(X: np.ndarray, norm: str = "subject_minmax", eps: float = 1e-6) -> np.ndarray:
    """Normalize all windows of one subject together. X shape: (n_windows, channels, bands)."""
    if norm == "none" or norm is None:
        return X.astype(np.float32, copy=False)
    X = X.astype(np.float32, copy=True)
    if norm == "subject_minmax":
        mn = X.min(axis=0, keepdims=True)
        mx = X.max(axis=0, keepdims=True)
        return ((X - mn) / (mx - mn + eps)).astype(np.float32)
    if norm == "subject_zscore":
        mean = X.mean(axis=0, keepdims=True)
        std = X.std(axis=0, keepdims=True)
        return ((X - mean) / (std + eps)).astype(np.float32)
    raise ValueError(f"Unknown norm: {norm}")


def build_train_features(root: str | Path, cfg: FeatureConfig):
    dep_dir, hc_dir, _ = get_data_dirs(root)
    X_all: List[np.ndarray] = []
    y_all: List[int] = []
    subject_all: List[str] = []
    group_all: List[str] = []
    trial_all: List[int] = []
    class_trial_all: List[int] = []
    win_all: List[int] = []
    source_all: List[str] = []

    for group, folder in [("DEP", dep_dir), ("HC", hc_dir)]:
        files = list_mat_files(folder)
        for path in files:
            subject_id = subject_id_from_path(path)
            neu, pos = load_train_subject(path, n_channels=cfg.n_channels)
            subject_X: List[np.ndarray] = []
            subject_meta: List[Tuple[int, int, int, str]] = []
            # Use trial_id 1-4 for neu, 5-8 for pos internally. Labels are 0/1.
            for label, data, offset in [(0, neu, 0), (1, pos, 4)]:
                trials = split_train_trials(data, n_trials=4)
                for local_tid, trial in enumerate(trials, start=1):
                    global_tid = offset + local_tid
                    for win_idx, (_, w) in enumerate(make_windows(trial, cfg.fs, cfg.window_sec, cfg.stride_sec), start=1):
                        subject_X.append(de_features(w, fs=cfg.fs))
                        subject_meta.append((label, global_tid, win_idx, str(path)))
            if not subject_X:
                continue
            subject_X_np = normalize_subject_features(np.stack(subject_X, axis=0), cfg.norm, cfg.eps)
            X_all.append(subject_X_np)
            for label, tid, win_idx, src in subject_meta:
                y_all.append(label)
                subject_all.append(subject_id)
                group_all.append(group)
                trial_all.append(tid)
                class_trial_all.append(tid if label == 0 else tid - 4)
                win_all.append(win_idx)
                source_all.append(src)

    if not X_all:
        raise RuntimeError("No training features were built. Check raw data folders and .mat keys.")
    X = np.concatenate(X_all, axis=0).astype(np.float32)
    y = np.asarray(y_all, dtype=np.int64)
    meta = {
        "subject_id": np.asarray(subject_all, dtype=object),
        "group": np.asarray(group_all, dtype=object),
        "trial_id": np.asarray(trial_all, dtype=np.int64),
        "class_trial_id": np.asarray(class_trial_all, dtype=np.int64),
        "window_id": np.asarray(win_all, dtype=np.int64),
        "source_file": np.asarray(source_all, dtype=object),
    }
    return X, y, meta


def build_test_features(root: str | Path, cfg: FeatureConfig):
    _, _, test_dir = get_data_dirs(root)
    X_all: List[np.ndarray] = []
    user_all: List[str] = []
    trial_all: List[int] = []
    win_all: List[int] = []
    source_all: List[str] = []

    for path in list_mat_files(test_dir):
        user_id = subject_id_from_path(path)
        eeg = load_test_subject(path, n_channels=cfg.n_channels)
        trials = split_test_trials(eeg, n_trials=8)
        subject_X: List[np.ndarray] = []
        subject_meta: List[Tuple[int, int, str]] = []
        for tid, trial in enumerate(trials, start=1):
            for win_idx, (_, w) in enumerate(make_windows(trial, cfg.fs, cfg.window_sec, cfg.stride_sec), start=1):
                subject_X.append(de_features(w, fs=cfg.fs))
                subject_meta.append((tid, win_idx, str(path)))
        if not subject_X:
            continue
        subject_X_np = normalize_subject_features(np.stack(subject_X, axis=0), cfg.norm, cfg.eps)
        X_all.append(subject_X_np)
        for tid, win_idx, src in subject_meta:
            user_all.append(user_id)
            trial_all.append(tid)
            win_all.append(win_idx)
            source_all.append(src)

    if not X_all:
        raise RuntimeError("No test features were built. Check raw/test folder and .mat keys.")
    X = np.concatenate(X_all, axis=0).astype(np.float32)
    meta = {
        "user_id": np.asarray(user_all, dtype=object),
        "trial_id": np.asarray(trial_all, dtype=np.int64),
        "window_id": np.asarray(win_all, dtype=np.int64),
        "source_file": np.asarray(source_all, dtype=object),
    }
    return X, meta


def feature_cache_name(window_sec: float, stride_sec: float, norm: str) -> str:
    ws = str(window_sec).replace(".", "p")
    ss = str(stride_sec).replace(".", "p")
    return f"de_w{ws}_s{ss}_{norm}"
