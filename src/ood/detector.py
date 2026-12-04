"""OOD detection scores (MSP, MaxLogit, Energy), ID-only threshold fitting, and AUROC/FPR@95."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def compute_ood_scores(logits: np.ndarray, method: str = "energy", temperature: float = 1.0) -> np.ndarray:
    """Compute higher-is-ID OOD score from raw logits."""
    if method == "msp":
        scaled = logits / max(temperature, 1e-4)
        scaled -= scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs.max(axis=1)
    if method == "max_logit":
        return logits.max(axis=1)
    if method == "energy":
        # Energy E(x) = -T * logsumexp(logits / T); higher -E(x) means more likely ID.
        t = max(temperature, 1e-4)
        scaled = logits / t
        m = scaled.max(axis=1, keepdims=True)
        lse = m[:, 0] + np.log(np.exp(scaled - m).sum(axis=1))
        return t * lse
    raise ValueError(f"Unknown OOD method: {method}")


def fit_tau_at_tpr(id_scores: np.ndarray, tpr_target: float = 0.95) -> float:
    """Fit OOD gate threshold tau strictly on ID val_calib (no OOD leakage)."""
    quantile = max(0.0, min(1.0, 1.0 - tpr_target))
    return float(np.quantile(id_scores, quantile))


def evaluate_ood_separation(id_scores: np.ndarray, ood_scores: np.ndarray) -> dict[str, float]:
    """Compute AUROC, AUPR, and FPR@95TPR (higher score = ID)."""
    y_true = np.concatenate([np.ones(len(id_scores)), np.zeros(len(ood_scores))])
    y_score = np.concatenate([id_scores, ood_scores])
    auroc = float(roc_auc_score(y_true, y_score))
    aupr = float(average_precision_score(y_true, y_score))
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.searchsorted(tpr, 0.95, side="left")
    fpr95 = float(fpr[min(idx, len(fpr) - 1)])
    return {"auroc": auroc, "aupr": aupr, "fpr95": fpr95}
