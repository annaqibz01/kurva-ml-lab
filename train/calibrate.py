"""Post-training L-BFGS-B temperature scaling calibrator."""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    """Compute Expected Calibration Error across confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(len(labels), 1)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:]):
        mask = (confidences > lo) & (confidences <= hi) if lo > 0.0 else (confidences >= lo) & (confidences <= hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return float(ece)


def optimize_temperature(logits: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Find optimal temperature T* minimizing NLL via L-BFGS-B and return (t_star, ece_after)."""
    logits_f64 = np.asarray(logits, dtype=np.float64)
    labels_i64 = np.asarray(labels, dtype=np.int64)
    n = len(labels_i64)
    if n == 0:
        raise ValueError("Cannot calibrate temperature on empty validation set")

    def nll_objective(t_arr: np.ndarray) -> float:
        t = float(t_arr[0])
        scaled = logits_f64 / t
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
        target_logits = shifted[np.arange(n), labels_i64]
        return float(np.mean(log_sum_exp - target_logits))

    res = minimize(nll_objective, x0=np.array([1.0]), bounds=[(0.05, 10.0)], method="L-BFGS-B")
    t_star = float(res.x[0])
    probs_after = _softmax(logits_f64 / t_star)
    ece_after = compute_ece(probs_after, labels_i64)
    return t_star, ece_after
