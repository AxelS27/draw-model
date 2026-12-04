"""Deep paper analyses on existing checkpoints: Completeness-Aware T(c), Distortion Heatmap, Paired Bootstrap CI, and Multi-Model Figures."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch

from src.calibration.metrics import (
    apply_temperature,
    binary_ece,
    build_target_pairs,
    compute_game_metrics,
    fit_temperature,
    paired_bootstrap_ci,
)
from src.data.scribbles import render_strokes_to_64x64
from src.evaluate import predict_logits
from src.models.factory import build_model
from src.viz.plots import PALETTE, plot_partial_curves, plot_reliability_diagram, save_fig, setup_pub_style

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
CKPT_DIR = ROOT / "checkpoints"
RUNS_DIR = ROOT / "results" / "runs"
FIG_DIR = ROOT / "results" / "figures"

ARCH_RUNS = [
    ("YOLOv8n-cls", "yolov8n_cls_ce_seed42.pt"),
    ("MobileNetV3-Large", "mobilenetv3_large_ce_seed42.pt"),
    ("EfficientNet-B0", "efficientnet_b0_ce_seed42.pt"),
    ("ResNet-18", "resnet18_ce_seed42.pt"),
]


def load_ckpt_model(ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ckpt["model_name"], num_classes=ckpt["num_classes"], in_channels=1, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model


def apply_distortion(imgs: np.ndarray, mode: str, seed: int = 42) -> np.ndarray:
    """Apply game sabotage / canvas distortions to 64x64 uint8 sketches."""
    rng = np.random.default_rng(seed)
    out = imgs.copy()
    if mode == "Clean":
        return out
    if mode == "H-Flip":
        return out[:, :, ::-1].copy()
    if mode == "Upside Down (180°)":
        return out[:, ::-1, ::-1].copy()
    if mode == "Jitter (±12°)":
        for i in range(len(out)):
            ang = float(rng.uniform(-12.0, 12.0))
            m = cv2.getRotationMatrix2D((32, 32), ang, 1.0)
            out[i] = cv2.warpAffine(out[i], m, (64, 64), flags=cv2.INTER_LINEAR, borderValue=0)
        return out
    if mode == "Ghost Ink (50% Drop)":
        # Randomly erase 50% of 4x4 stroke blocks
        mask = rng.random((len(out), 16, 16)) > 0.50
        mask = np.repeat(np.repeat(mask, 4, axis=1), 4, axis=2)
        out[~mask] = 0
        return out
    raise ValueError(mode)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hard_neg_map = {int(k): int(v) for k, v in json.loads((DATA_DIR / "hard_neg_map.json").read_text()).items()}
    game_100_idx = np.arange(100, dtype=np.int64)

    vc_x = np.load(PROC_DIR / "val_calib_x.npy")
    vc_y = np.load(PROC_DIR / "val_calib_y.npy")
    te_x = np.load(PROC_DIR / "test_clean_x.npy")
    te_y = np.load(PROC_DIR / "test_clean_y.npy")
    partial_records = json.loads((PROC_DIR / "partial_test_strokes.json").read_text())

    # Subsample 10,000 test_clean images (40/class) for fast distortion benchmark
    dist_idx = np.concatenate([np.arange(c * 500, c * 500 + 40) for c in range(250)])
    dist_x_clean = te_x[dist_idx]
    dist_y = te_y[dist_idx]
    dist_modes = ["Clean", "H-Flip", "Jitter (±12°)", "Upside Down (180°)", "Ghost Ink (50% Drop)"]

    img_idx, targets, z_bin, _ = build_target_pairs(te_y, game_100_idx, hard_neg_map, seed=42)

    reliability_curves = {}
    target_probs_by_model = {}
    dist_acc_matrix = np.zeros((len(ARCH_RUNS), len(dist_modes)))
    dist_conf_matrix = np.zeros((len(ARCH_RUNS), len(dist_modes)))
    summary = {"models": {}, "paired_bootstrap": {}, "completeness_tc": {}, "distortions": {}}

    for row_i, (label, fname) in enumerate(ARCH_RUNS):
        ckpt_path = CKPT_DIR / fname
        model = load_ckpt_model(ckpt_path, device)
        vc_logits = predict_logits(model, vc_x, device)[:, :250]
        te_logits = predict_logits(model, te_x, device)[:, :250]
        t_global = fit_temperature(vc_logits, vc_y)
        te_probs_raw = apply_temperature(te_logits, 1.0)
        te_probs_ts = apply_temperature(te_logits, t_global)

        p_raw = te_probs_raw[img_idx, targets]
        p_ts = te_probs_ts[img_idx, targets]
        reliability_curves[label] = (p_raw, z_bin)
        target_probs_by_model[label] = p_raw

        # Distortion stress test
        summary["distortions"][label] = {}
        for col_j, mode in enumerate(dist_modes):
            dx = apply_distortion(dist_x_clean, mode, seed=42)
            d_logits = predict_logits(model, dx, device)[:, :250]
            d_probs = apply_temperature(d_logits, t_global)
            acc = float((d_logits.argmax(axis=1) == dist_y).mean())
            mean_target_conf = float(d_probs[np.arange(len(dist_y)), dist_y].mean())
            dist_acc_matrix[row_i, col_j] = acc * 100.0
            dist_conf_matrix[row_i, col_j] = mean_target_conf * 100.0
            summary["distortions"][label][mode] = {"acc_pct": round(acc * 100, 2), "mean_target_conf_pct": round(mean_target_conf * 100, 2)}

        # Completeness-Aware T(c) vs Global T on partial strokes (split 50/50 into partial_calib / partial_test)
        if label in {"ResNet-18", "YOLOv8n-cls"}:
            tc_res = {}
            for frac in [0.25, 0.50, 0.75, 1.00]:
                imgs, ys = [], []
                for rec in partial_records:
                    im = render_strokes_to_64x64(rec["drawing"], max_time_frac=frac)
                    if im is not None:
                        imgs.append(im)
                        ys.append(rec["label"])
                px = np.stack(imgs, axis=0)
                py = np.array(ys, dtype=np.int64)
                # Stratified even/odd split so both partial_calib and partial_test contain all 250 classes (including 0..99)
                p_logits_cal = predict_logits(model, px[::2], device)[:, :250]
                p_logits_tst = predict_logits(model, px[1::2], device)[:, :250]

                t_c = fit_temperature(p_logits_cal, py[::2])
                gm_glob = compute_game_metrics(apply_temperature(p_logits_tst, t_global), py[1::2], game_100_idx, hard_neg_map)
                gm_tc = compute_game_metrics(apply_temperature(p_logits_tst, t_c), py[1::2], game_100_idx, hard_neg_map)
                tc_res[str(int(frac * 100))] = {
                    "T_global": round(t_global, 3),
                    "T_c": round(t_c, 3),
                    "ece_global": round(gm_glob["target_ece"], 4),
                    "ece_tc": round(gm_tc["target_ece"], 4),
                    "fbr_global": round(gm_glob["fbr_id_neg"], 4),
                    "fbr_tc": round(gm_tc["fbr_id_neg"], 4),
                }
            summary["completeness_tc"][label] = tc_res
        print(f"[EXTRA] Finished analysis for {label}", flush=True)

    # Paired Bootstrap 95% CI (Brier score difference on identical (x, y_t) pairs)
    for cmp_name in ["YOLOv8n-cls", "EfficientNet-B0", "MobileNetV3-Large"]:
        brier_res = (target_probs_by_model["ResNet-18"] - z_bin) ** 2
        brier_cmp = (target_probs_by_model[cmp_name] - z_bin) ** 2
        ci = paired_bootstrap_ci(lambda x: float(np.mean(x)), brier_res, brier_cmp, n_resamples=1000, seed=42)
        summary["paired_bootstrap"][f"ResNet-18 minus {cmp_name} (Brier)"] = ci

    # 1. Multi-architecture colorful Reliability Diagram
    plot_reliability_diagram(
        reliability_curves,
        FIG_DIR,
        name="fig_multi_reliability",
        title="Target-Conditional Reliability Across 4 Architectures (250 Classes)",
    )

    # 2. Completeness-Aware T(c) vs Global T colorful curve
    fracs = [25, 50, 75, 100]
    plot_partial_curves(
        fracs,
        {
            "ResNet-18 (Global T)": [summary["completeness_tc"]["ResNet-18"][str(f)]["ece_global"] for f in fracs],
            "ResNet-18 (Completeness T(c))": [summary["completeness_tc"]["ResNet-18"][str(f)]["ece_tc"] for f in fracs],
            "YOLOv8n-cls (Global T)": [summary["completeness_tc"]["YOLOv8n-cls"][str(f)]["ece_global"] for f in fracs],
            "YOLOv8n-cls (Completeness T(c))": [summary["completeness_tc"]["YOLOv8n-cls"][str(f)]["ece_tc"] for f in fracs],
        },
        ylabel="Target-Conditional ECE (lower is better)",
        title="Partial-Sketch Calibration: Global T vs Completeness-Aware T(c)",
        out_dir=FIG_DIR,
        name="fig_partial_global_vs_tc",
    )

    # 3. Colorful Sabotage & Distortion Robustness Heatmap (Accuracy + Mean Confidence side-by-side)
    setup_pub_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    row_labels = [x[0] for x in ARCH_RUNS]

    sns.heatmap(
        dist_acc_matrix,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        xticklabels=dist_modes,
        yticklabels=row_labels,
        vmin=0,
        vmax=90,
        cbar_kws={"label": "Top-1 Accuracy (%)"},
        ax=axes[0],
    )
    axes[0].set_title("Accuracy Under Game Distortions (%)")
    axes[0].tick_params(axis="x", rotation=20)

    sns.heatmap(
        dist_conf_matrix,
        annot=True,
        fmt=".1f",
        cmap="magma",
        xticklabels=dist_modes,
        yticklabels=row_labels,
        vmin=0,
        vmax=90,
        cbar_kws={"label": "Mean Target Confidence (%)"},
        ax=axes[1],
    )
    axes[1].set_title("Target Confidence Degradation Under Distortions (%)")
    axes[1].tick_params(axis="x", rotation=20)

    save_fig(fig, FIG_DIR, "fig_distortion_heatmap")

    out_path = RUNS_DIR / "extra_analysis.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved extra analysis to {out_path} and colorful figures to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
