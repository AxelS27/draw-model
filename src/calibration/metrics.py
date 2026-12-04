"""Target-conditional calibration, game-centric metrics, Temperature Scaling, and paired bootstrap."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize_scalar


def build_target_pairs(
    labels: np.ndarray,
    game_class_indices: np.ndarray,
    hard_neg_map: dict[int, int],
    pos_ratio: float = 0.50,
    rand_neg_ratio: float = 0.25,
    hard_neg_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build explicit (image_idx, target_y_t, z_binary, pair_type) evaluation pairs.

    Target y_t is ALWAYS drawn from `game_class_indices` (the 100 game prompts),
    while images may come from any of the 250 ID classes.
    pair_type: 0 = positive, 1 = random negative, 2 = hard negative.
    """
    assert np.isclose(pos_ratio + rand_neg_ratio + hard_neg_ratio, 1.0)
    rng = np.random.default_rng(seed)
    game_set = set(game_class_indices.tolist())

    # Positive candidates: samples whose true label is in the 100 game prompts.
    game_mask = np.isin(labels, game_class_indices)
    pos_pool = np.where(game_mask)[0]
    all_pool = np.arange(len(labels))

    n_total = len(pos_pool)
    n_pos = int(round(n_total * pos_ratio))
    n_rand = int(round(n_total * rand_neg_ratio))
    n_hard = n_total - n_pos - n_rand

    pos_idx = rng.choice(pos_pool, size=n_pos, replace=n_pos > len(pos_pool))
    pos_targets = labels[pos_idx]

    rand_idx = rng.choice(all_pool, size=n_rand, replace=True)
    rand_targets = np.empty(n_rand, dtype=np.int64)
    for i, img_i in enumerate(rand_idx):
        true_y = int(labels[img_i])
        t = int(rng.choice(game_class_indices))
        while t == true_y:
            t = int(rng.choice(game_class_indices))
        rand_targets[i] = t

    hard_idx = rng.choice(all_pool, size=n_hard, replace=True)
    hard_targets = np.empty(n_hard, dtype=np.int64)
    for i, img_i in enumerate(hard_idx):
        true_y = int(labels[img_i])
        cand = hard_neg_map.get(true_y)
        if cand is None or cand == true_y or cand not in game_set:
            t = int(rng.choice(game_class_indices))
            while t == true_y:
                t = int(rng.choice(game_class_indices))
            cand = t
        hard_targets[i] = cand

    img_indices = np.concatenate([pos_idx, rand_idx, hard_idx])
    targets = np.concatenate([pos_targets, rand_targets, hard_targets])
    z_binary = np.concatenate([
        np.ones(n_pos, dtype=np.int64),
        np.zeros(n_rand + n_hard, dtype=np.int64),
    ])
    pair_type = np.concatenate([
        np.zeros(n_pos, dtype=np.int64),
        np.ones(n_rand, dtype=np.int64),
        np.full(n_hard, 2, dtype=np.int64),
    ])
    return img_indices, targets, z_binary, pair_type


def binary_ece(probs: np.ndarray, z_binary: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error on binary target probabilities p(y_t | x) vs z in {0, 1}."""
    if len(probs) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for lo, hi in zip(bins[:-1], bins[1:]):
        if hi == 1.0:
            mask = (probs >= lo) & (probs <= hi)
        else:
            mask = (probs >= lo) & (probs < hi)
        count = int(mask.sum())
        if count > 0:
            acc = float(z_binary[mask].mean())
            conf = float(probs[mask].mean())
            ece += (count / n) * abs(acc - conf)
    return float(ece)


def compute_game_metrics(
    probs_matrix: np.ndarray,
    labels: np.ndarray,
    game_class_indices: np.ndarray,
    hard_neg_map: dict[int, int],
    ood_scores: np.ndarray | None = None,
    tau: float | None = None,
    bonus_threshold: float = 0.85,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Target-ECE (overall, pos-only, neg-only), Brier, TBR, and FBR on ID pairs."""
    img_idx, targets, z_bin, pair_type = build_target_pairs(
        labels, game_class_indices, hard_neg_map, seed=seed
    )
    p_target = probs_matrix[img_idx, targets]
    gate_pass = np.ones(len(img_idx), dtype=bool)
    if ood_scores is not None and tau is not None:
        gate_pass = ood_scores[img_idx] >= tau

    bonus = (p_target >= bonus_threshold) & gate_pass
    pos_mask = z_bin == 1
    neg_mask = z_bin == 0
    hard_mask = pair_type == 2

    return {
        "target_ece": binary_ece(p_target, z_bin),
        "target_ece_pts": binary_ece(p_target, z_bin) * 1000.0,
        "target_ece_pos_only": binary_ece(p_target[pos_mask], z_bin[pos_mask]),
        "target_ece_neg_only": binary_ece(p_target[neg_mask], z_bin[neg_mask]),
        "brier_target": float(np.mean((p_target - z_bin) ** 2)),
        "tbr": float(bonus[pos_mask].mean()),
        "fbr_id_neg": float(bonus[neg_mask].mean()),
        "fbr_id_hard_neg": float(bonus[hard_mask].mean()),
    }


def compute_ood_fbr(
    probs_matrix: np.ndarray,
    game_class_indices: np.ndarray,
    ood_scores: np.ndarray | None = None,
    tau: float | None = None,
    bonus_threshold: float = 0.85,
) -> dict[str, float]:
    """Compute FBR-avg (mean over 100 game targets) and FBR-worst (max_t >= 0.85) on OOD/scribbles."""
    p_game = probs_matrix[:, game_class_indices]
    gate_pass = np.ones(len(probs_matrix), dtype=bool)
    if ood_scores is not None and tau is not None:
        gate_pass = ood_scores >= tau

    bonus_mat = (p_game >= bonus_threshold) & gate_pass[:, None]
    fbr_avg = float(bonus_mat.mean())
    fbr_worst = float(bonus_mat.any(axis=1).mean())
    return {"fbr_avg": fbr_avg, "fbr_worst": fbr_worst}


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit scalar Temperature T > 0 on val_calib by minimizing NLL using exact 1D bounded search."""
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()

    def nll_loss(t: float) -> float:
        return F.cross_entropy(logits_t / t, labels_t).item()

    res = minimize_scalar(nll_loss, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Return softmax probabilities after dividing logits by temperature T."""
    scaled = logits / max(temperature, 1e-4)
    scaled -= scaled.max(axis=1, keepdims=True)
    exp_s = np.exp(scaled)
    return exp_s / exp_s.sum(axis=1, keepdims=True)


def paired_bootstrap_ci(
    metric_fn,
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute paired bootstrap 95% CI for difference (metric(A) - metric(B)) on identical samples."""
    assert len(a_vals) == len(b_vals)
    rng = np.random.default_rng(seed)
    n = len(a_vals)
    diffs = np.empty(n_resamples, dtype=np.float64)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        diffs[i] = metric_fn(a_vals[idx]) - metric_fn(b_vals[idx])
    return {
        "diff_mean": float(diffs.mean()),
        "ci_low": float(np.percentile(diffs, 2.5)),
        "ci_high": float(np.percentile(diffs, 97.5)),
    }
