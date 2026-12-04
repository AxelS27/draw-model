"""Evaluate the production 100-class best_quickdraw_yolo.pt using its native 3-channel 64x64 BGR pipeline."""
from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from src.calibration.metrics import (
    apply_temperature,
    compute_game_metrics,
    compute_ood_fbr,
    fit_temperature,
)
from src.ood.detector import compute_ood_scores, evaluate_ood_separation, fit_tau_at_tpr

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
RUNS_DIR = ROOT / "results" / "runs"
PROD_YOLO_PATH = Path(r"D:\Coding\draw-it-right\model-service\best_quickdraw_yolo.pt")


def predict_yolo_probs_and_logits(yolo: YOLO, x_gray: np.ndarray, batch_size: int = 256) -> np.ndarray:
    """Run production YOLOv8-cls on 64x64 grayscale converted to 3-channel BGR (matching server.py).

    Returns log-probabilities (pseudo-logits up to a constant) or raw probabilities.
    """
    device = 0 if torch.cuda.is_available() else "cpu"
    probs_list = []
    for i in range(0, len(x_gray), batch_size):
        chunk = x_gray[i : i + batch_size]
        bgr_list = [cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) for img in chunk]
        res = yolo.predict(bgr_list, imgsz=64, device=device, batch=len(bgr_list), verbose=False)
        batch_probs = np.stack([r.probs.data.detach().cpu().numpy() for r in res], axis=0)
        probs_list.append(batch_probs)
    return np.concatenate(probs_list, axis=0)


def main() -> None:
    if not PROD_YOLO_PATH.exists():
        raise FileNotFoundError(f"Production YOLO model not found at {PROD_YOLO_PATH}")

    yolo = YOLO(str(PROD_YOLO_PATH))
    yolo_names = [yolo.names[i] for i in range(len(yolo.names))]
    game_100 = json.loads((DATA_DIR / "game_100_classes.json").read_text(encoding="utf-8"))

    # Align YOLO class output indices to our game_100_classes.json ordering (0..99)
    perm = [yolo_names.index(c) for c in game_100]

    hard_neg_map = {int(k): int(v) for k, v in json.loads((DATA_DIR / "hard_neg_map.json").read_text()).items()}
    strat = json.loads((DATA_DIR / "near_ood_stratification.json").read_text())
    hard_ood_set = set(strat["hard_indices"])
    game_100_idx = np.arange(100, dtype=np.int64)

    # Filter val_calib and test_clean to the 100 game classes
    vc_x = np.load(PROC_DIR / "val_calib_x.npy")
    vc_y = np.load(PROC_DIR / "val_calib_y.npy")
    vc_mask = vc_y < 100
    vc_x, vc_y = vc_x[vc_mask], vc_y[vc_mask]

    te_x = np.load(PROC_DIR / "test_clean_x.npy")
    te_y = np.load(PROC_DIR / "test_clean_y.npy")
    te_mask = te_y < 100
    te_x, te_y = te_x[te_mask], te_y[te_mask]

    ood_x = np.load(PROC_DIR / "near_ood_x.npy")
    ood_y = np.load(PROC_DIR / "near_ood_y.npy")
    scr_x = np.load(PROC_DIR / "test_ood_scribbles.npy")

    print("Running production best_quickdraw_yolo.pt on 100 game classes + Near-OOD + Scribbles...", flush=True)
    vc_probs = predict_yolo_probs_and_logits(yolo, vc_x)[:, perm]
    te_probs = predict_yolo_probs_and_logits(yolo, te_x)[:, perm]
    ood_probs = predict_yolo_probs_and_logits(yolo, ood_x)[:, perm]
    scr_probs = predict_yolo_probs_and_logits(yolo, scr_x)[:, perm]

    # Convert probs -> log(probs) for post-hoc Temperature Scaling
    eps = 1e-7
    vc_logp = np.log(np.clip(vc_probs, eps, 1.0))
    te_logp = np.log(np.clip(te_probs, eps, 1.0))
    ood_logp = np.log(np.clip(ood_probs, eps, 1.0))
    scr_logp = np.log(np.clip(scr_probs, eps, 1.0))

    temp_t = fit_temperature(vc_logp, vc_y)
    te_probs_ts = apply_temperature(te_logp, temp_t)
    ood_probs_ts = apply_temperature(ood_logp, temp_t)
    scr_probs_ts = apply_temperature(scr_logp, temp_t)

    top1 = float((te_probs.argmax(axis=1) == te_y).mean())
    gm_raw = compute_game_metrics(te_probs, te_y, game_100_idx, hard_neg_map)
    gm_ts = compute_game_metrics(te_probs_ts, te_y, game_100_idx, hard_neg_map)

    hard_mask = np.isin(ood_y, list(hard_ood_set))
    easy_mask = ~hard_mask

    vc_msp = vc_probs.max(axis=1)
    tau_msp_95 = fit_tau_at_tpr(vc_msp, tpr_target=0.95)
    te_msp = te_probs.max(axis=1)
    ood_msp = ood_probs.max(axis=1)
    scr_msp = scr_probs.max(axis=1)

    out = {
        "model": "prod_best_quickdraw_yolo_100",
        "size_mb": round(PROD_YOLO_PATH.stat().st_size / (1024 ** 2), 2),
        "top1_game100": round(top1, 4),
        "temperature_T": round(temp_t, 4),
        "tau_msp_tpr95": round(tau_msp_95, 4),
        "game_metrics_raw": gm_raw,
        "game_metrics_ts": gm_ts,
        "near_ood_hard": {
            "sep_msp": evaluate_ood_separation(te_msp, ood_msp[hard_mask]),
            "fbr_raw": compute_ood_fbr(ood_probs[hard_mask], game_100_idx),
            "fbr_ts": compute_ood_fbr(ood_probs_ts[hard_mask], game_100_idx),
        },
        "near_ood_easy": {
            "sep_msp": evaluate_ood_separation(te_msp, ood_msp[easy_mask]),
            "fbr_raw": compute_ood_fbr(ood_probs[easy_mask], game_100_idx),
            "fbr_ts": compute_ood_fbr(ood_probs_ts[easy_mask], game_100_idx),
        },
        "scribbles_disjoint": {
            "sep_msp": evaluate_ood_separation(te_msp, scr_msp),
            "fbr_raw": compute_ood_fbr(scr_probs, game_100_idx),
            "fbr_ts": compute_ood_fbr(scr_probs_ts, game_100_idx),
        },
    }
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RUNS_DIR / "eval_prod_yolo100.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"[PROD YOLO] Top1(100)={top1*100:.2f}% | Target-ECE: {gm_raw['target_ece']:.4f} -> {gm_ts['target_ece']:.4f} | "
        f"Scribble FBR-worst: {out['scribbles_disjoint']['fbr_raw']['fbr_worst']*100:.1f}% -> "
        f"{out['scribbles_disjoint']['fbr_ts']['fbr_worst']*100:.1f}% | "
        f"MSP AUROC(Scribble)={out['scribbles_disjoint']['sep_msp']['auroc']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
