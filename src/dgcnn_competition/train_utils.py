from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, balanced_accuracy_score, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader, Dataset


class EEGWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray | None = None):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = None if y is None else torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return self.X.shape[0]

    def __getitem__(self, idx):
        if self.y is None:
            return self.X[idx]
        return self.X[idx], self.y[idx]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def configure_torch_runtime(num_threads: int | None = 4) -> None:
    if num_threads is not None and num_threads > 0:
        torch.set_num_threads(int(num_threads))
        try:
            torch.set_num_interop_threads(max(1, int(num_threads)))
        except RuntimeError:
            pass


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def predict_proba(model: nn.Module, X: np.ndarray, batch_size: int = 256, device: torch.device | None = None) -> np.ndarray:
    if device is None:
        device = get_device()
    loader = DataLoader(EEGWindowDataset(X), batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    probs: List[np.ndarray] = []
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            logits = model(xb)
            prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
            probs.append(prob)
    return np.concatenate(probs, axis=0)


def evaluate_window_and_trial(
    y_true: np.ndarray,
    prob: np.ndarray,
    subject_id: np.ndarray,
    trial_id: np.ndarray,
    group: np.ndarray | None = None,
) -> Dict:
    y_true = np.asarray(y_true).astype(int)
    prob1 = prob[:, 1]
    pred = np.argmax(prob, axis=1)
    out: Dict = {}
    out["window_acc"] = float(accuracy_score(y_true, pred))
    out["window_balanced_acc"] = float(balanced_accuracy_score(y_true, pred))
    try:
        out["window_auc"] = float(roc_auc_score(y_true, prob1))
    except ValueError:
        out["window_auc"] = None

    df = pd.DataFrame(
        {
            "subject_id": subject_id,
            "trial_id": trial_id,
            "y": y_true,
            "prob1": prob1,
            "pred_window": pred,
        }
    )
    if group is not None:
        df["group"] = group
    trial = (
        df.groupby(["subject_id", "trial_id"], as_index=False)
        .agg(y=("y", "first"), prob1=("prob1", "mean"), group=("group", "first") if group is not None else ("y", "first"))
    )
    trial["pred"] = (trial["prob1"] >= 0.5).astype(int)
    out["trial_acc"] = float(accuracy_score(trial["y"], trial["pred"]))
    out["trial_balanced_acc"] = float(balanced_accuracy_score(trial["y"], trial["pred"]))
    try:
        out["trial_auc"] = float(roc_auc_score(trial["y"], trial["prob1"]))
    except ValueError:
        out["trial_auc"] = None

    cm = confusion_matrix(trial["y"], trial["pred"], labels=[0, 1])
    out["trial_confusion_matrix_0_1"] = cm.tolist()
    for cls in [0, 1]:
        mask = trial["y"].values == cls
        out[f"trial_acc_class_{cls}"] = float((trial.loc[mask, "pred"].values == cls).mean()) if mask.any() else None
    if group is not None:
        group_scores = {}
        for g, sub in trial.groupby("group"):
            group_scores[str(g)] = float(accuracy_score(sub["y"], sub["pred"]))
        out["trial_acc_by_group"] = group_scores
    return out


def train_one_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    val_meta: Dict | None = None,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 20,
    device: torch.device | None = None,
    log_prefix: str = "",
):
    if device is None:
        device = get_device()
    model.to(device)
    train_loader = DataLoader(
        EEGWindowDataset(X_train, y_train), batch_size=batch_size, shuffle=True, num_workers=0, drop_last=False
    )
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=8)

    best_score = -1.0
    best_state = None
    best_metrics = None
    bad_epochs = 0

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(1) == yb).sum().item())
            total += len(yb)
        train_loss = total_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        if X_val is not None and y_val is not None and val_meta is not None:
            prob = predict_proba(model, X_val, batch_size=max(batch_size * 2, 128), device=device)
            metrics = evaluate_window_and_trial(
                y_val,
                prob,
                subject_id=val_meta["subject_id"],
                trial_id=val_meta["trial_id"],
                group=val_meta.get("group"),
            )
            score = metrics["trial_acc"]
            scheduler.step(score)
            msg = (
                f"{log_prefix}Epoch {ep:03d}/{epochs} | loss={train_loss:.4f} | train_acc={train_acc:.4f} "
                f"| val_window_acc={metrics['window_acc']:.4f} | val_trial_acc={metrics['trial_acc']:.4f}"
            )
            print(msg, flush=True)
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_metrics = metrics
                bad_epochs = 0
            else:
                bad_epochs += 1
            if patience > 0 and bad_epochs >= patience:
                print(f"{log_prefix}Early stopping at epoch {ep}; best_trial_acc={best_score:.4f}", flush=True)
                break
        else:
            print(f"{log_prefix}Epoch {ep:03d}/{epochs} | loss={train_loss:.4f} | train_acc={train_acc:.4f}", flush=True)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_metrics = {"train_loss": train_loss, "train_acc": train_acc}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best_metrics


def aggregate_test_trials(prob: np.ndarray, user_id: np.ndarray, trial_id: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"user_id": user_id, "trial_id": trial_id.astype(int), "prob": prob[:, 1]})
    trial = df.groupby(["user_id", "trial_id"], as_index=False).agg(prob=("prob", "mean"))
    trial["Emotion_label"] = (trial["prob"] >= 0.5).astype(int)
    trial = trial.sort_values(["user_id", "trial_id"], kind="stable").reset_index(drop=True)
    return trial
