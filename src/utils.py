"""
utils.py
--------
Shared utility functions for the PIGDT framework.

Reference:
    Purboyo TW (2025) Physics-Informed Generative Digital Twin with Graph Neural
    Networks for Personalized Multi-Class ECG-Based Heart Disease Detection.
"""

import numpy as np
import torch
import random
import os
import json
import logging
from typing import Tuple, List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int = 42) -> None:
    """Fix random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device() -> torch.device:
    """Return best available compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Pan-Tompkins R-peak Detection (Section 3.1)
# ─────────────────────────────────────────────────────────────────────────────

def pan_tompkins_rpeak(ecg: np.ndarray,
                       fs: float = 360.0) -> np.ndarray:
    """
    Modified Pan-Tompkins R-peak detector with adaptive thresholding.

    Parameters
    ----------
    ecg : (N,) float array — single-lead ECG signal
    fs  : sampling frequency in Hz

    Returns
    -------
    r_peaks : (M,) integer array of sample indices
    """
    from scipy.signal import butter, filtfilt
    nyq = fs / 2.0

    # 1. Band-pass filter (5–15 Hz)
    b, a = butter(1, [5.0 / nyq, 15.0 / nyq], btype="band")
    filtered = filtfilt(b, a, ecg)

    # 2. Differentiate
    diff = np.diff(filtered, prepend=filtered[0])

    # 3. Square
    squared = diff ** 2

    # 4. Moving-window integration (150 ms window)
    win = int(0.150 * fs)
    integrated = np.convolve(squared, np.ones(win) / win, mode="same")

    # 5. Adaptive threshold
    threshold = 0.5 * np.max(integrated[:int(2 * fs)])
    min_dist  = int(0.20 * fs)          # minimum 200 ms refractory period

    r_peaks: List[int] = []
    for i in range(1, len(integrated) - 1):
        if (integrated[i] > threshold
                and integrated[i] >= integrated[i - 1]
                and integrated[i] >= integrated[i + 1]):
            if not r_peaks or (i - r_peaks[-1]) >= min_dist:
                # Refine to maximum within ±25 ms window
                win2 = int(0.025 * fs)
                lo = max(0, i - win2)
                hi = min(len(ecg) - 1, i + win2)
                r_peaks.append(int(lo + np.argmax(np.abs(ecg[lo:hi + 1]))))
            # Adaptive threshold update
            threshold = 0.875 * threshold + 0.125 * integrated[i]

    return np.array(r_peaks, dtype=np.int64)


# ─────────────────────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────────────────────

def get_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s | %(name)s | %(levelname)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")
    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# WFDB dataset I/O
# ─────────────────────────────────────────────────────────────────────────────

def save_wfdb(signal: np.ndarray,
              label: int,
              record_name: str,
              save_dir: str,
              fs: float = 360.0) -> None:
    """
    Save a synthetic ECG signal in WFDB format.

    Requires the ``wfdb`` package (pip install wfdb).
    """
    import wfdb
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, record_name)
    wfdb.wrsamp(
        record_name=record_name,
        fs=int(fs),
        units=["mV"],
        sig_name=["ECG"],
        p_signal=signal.reshape(-1, 1),
        write_dir=save_dir,
        comments=[f"class={label}"],
    )


def load_wfdb(record_path: str) -> Tuple[np.ndarray, int, float]:
    """
    Load a WFDB record.

    Returns
    -------
    signal : (N,) float array
    label  : int class label (parsed from comments)
    fs     : sampling frequency
    """
    import wfdb
    record = wfdb.rdrecord(record_path)
    signal = record.p_signal[:, 0].astype(np.float32)
    fs     = float(record.fs)
    label_str = next((c for c in record.comments if c.startswith("class=")), "class=0")
    label = int(label_str.split("=")[1])
    return signal, label, fs


# ─────────────────────────────────────────────────────────────────────────────
# Train/test split (stratified)
# ─────────────────────────────────────────────────────────────────────────────

def stratified_split(signals: np.ndarray,
                     labels:  np.ndarray,
                     train_ratio: float = 0.80,
                     seed: int = 42
                     ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Stratified train/test split preserving class balance.

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    tr_idx, te_idx = [], []

    for c in classes:
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_train = int(len(idx) * train_ratio)
        tr_idx.extend(idx[:n_train].tolist())
        te_idx.extend(idx[n_train:].tolist())

    tr_idx = np.array(tr_idx)
    te_idx = np.array(te_idx)
    return signals[tr_idx], signals[te_idx], labels[tr_idx], labels[te_idx]


# ─────────────────────────────────────────────────────────────────────────────
# Metrics helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray,
                    y_pred: np.ndarray,
                    y_prob: Optional[np.ndarray] = None) -> dict:
    """
    Compute accuracy, macro-F1, precision, recall, and optionally AUC.

    Parameters
    ----------
    y_true : (N,) integer ground-truth labels
    y_pred : (N,) integer predicted labels
    y_prob : (N, C) class probability matrix for AUC (optional)
    """
    from sklearn.metrics import (accuracy_score, f1_score,
                                  precision_score, recall_score,
                                  roc_auc_score)
    metrics = {
        "accuracy" : float(accuracy_score(y_true, y_pred)),
        "macro_f1" : float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall"   : float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if y_prob is not None:
        try:
            metrics["auc"] = float(
                roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro")
            )
        except Exception:
            metrics["auc"] = float("nan")
    return metrics


def bootstrap_ci(y_true: np.ndarray,
                 y_pred: np.ndarray,
                 n_boot: int = 1000,
                 ci: float = 0.95,
                 seed: int = 42) -> Tuple[float, float, float]:
    """
    Bootstrap 95 % confidence interval for accuracy.

    Returns
    -------
    (mean_acc, lower_bound, upper_bound)
    """
    from sklearn.metrics import accuracy_score
    rng  = np.random.default_rng(seed)
    accs = []
    n    = len(y_true)
    for _ in range(n_boot):
        idx  = rng.choice(n, n, replace=True)
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
    alpha = (1 - ci) / 2
    return float(np.mean(accs)), float(np.quantile(accs, alpha)), float(np.quantile(accs, 1 - alpha))


# ─────────────────────────────────────────────────────────────────────────────
# Weight I/O
# ─────────────────────────────────────────────────────────────────────────────

def save_checkpoint(model: torch.nn.Module,
                    path: str,
                    extra: Optional[dict] = None) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = {"state_dict": model.state_dict()}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_checkpoint(model: torch.nn.Module,
                    path: str,
                    device: Optional[torch.device] = None) -> dict:
    if device is None:
        device = get_device()
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    return {k: v for k, v in checkpoint.items() if k != "state_dict"}


# ─────────────────────────────────────────────────────────────────────────────
# JSON results persistence
# ─────────────────────────────────────────────────────────────────────────────

def save_results(results: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump(results, fh, indent=2)


def load_results(path: str) -> dict:
    with open(path) as fh:
        return json.load(fh)
