"""Comprehensive evaluation: Target-ECE, FBR-avg/worst, Near-OOD Hard/Easy, Partial-Stroke, RQ5, and p50/p95 Latency."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO

from src.calibration.metrics import (
    apply_temperature,
    build_target_pairs,
    compute_game_metrics,
    compute_ood_fbr,
    fit_temperature,
)
from src.data.scribbles import render_strokes_to_64x64
from src.models.factory import build_model
from src.ood.detector import compute_ood_scores, evaluate_ood_separation, fit_tau_at_tpr
from src.viz.plots import (
    plot_pareto_frontier,
    plot_partial_curves,
    plot_reliability_diagram,
    plot_score_densities,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
PROC_DIR = DATA_DIR / "processed"
RUNS_DIR = ROOT / "results" / "runs"
FIG_DIR = ROOT / "results" / "figures"
PROD_YOLO_PATH = Path(r"D:\Coding\draw-it-right\model-service\best_quickdraw_yolo.pt")


@torch.no_grad()
def predict_logits(model: torch.nn.Module, x_arr: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    outs = []
    for i in range(0, len(x_arr), batch_size):
        bx = torch.from_numpy(np.array(x_arr[i : i + batch_size])).unsqueeze(1).to(device, non_blocking=True).float() / 255.0
        with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
            logits = model(bx)
        outs.append(logits.float().cpu().numpy())
    return np.concatenate(outs, axis=0)


@torch.no_grad()
def benchmark_latency(model: torch.nn.Module, device: torch.device, batch_sizes: list[int] = [1, 10, 20, 40], runs: int = 100) -> dict:
    model.eval()
    stats = {}
    for bs in batch_sizes:
        dummy = torch.randn(bs, 1, 64, 64, device=device)
        # Warmup
        for _ in range(15):
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms = []
        for _ in range(runs):
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        stats[f"bs_{bs}"] = {
            "p50_ms": round(float(np.percentile(times_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(times_ms, 95)), 3),
        }
    return stats


def evaluate_checkpoint(ckpt_path: Path) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_name = ckpt["model_name"]
    loss_name = ckpt["loss_name"]
    seed = ckpt["seed"]
    num_classes = ckpt["num_classes"]
    run_id = f"{model_name}_{loss_name}_seed{seed}"

    model = build_model(model_name, num_classes=num_classes, in_channels=1, pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    hard_neg_map = {int(k): int(v) for k, v in json.loads((DATA_DIR / "hard_neg_map.json").read_text()).items()}
    strat = json.loads((DATA_DIR / "near_ood_stratification.json").read_text())
    hard_ood_set = set(strat["hard_indices"])
    game_100_idx = np.arange(100, dtype=np.int64)

    vc_x = np.load(PROC_DIR / "val_calib_x.npy")
    vc_y = np.load(PROC_DIR / "val_calib_y.npy")
    te_x = np.load(PROC_DIR / "test_clean_x.npy")
    te_y = np.load(PROC_DIR / "test_clean_y.npy")
    tm_x = np.load(PROC_DIR / "test_mixed_x.npy")
    tm_y = np.load(PROC_DIR / "test_mixed_y.npy")
    ood_x = np.load(PROC_DIR / "near_ood_x.npy")
    ood_y = np.load(PROC_DIR / "near_ood_y.npy")
    scr_x = np.load(PROC_DIR / "test_ood_scribbles.npy")

    # 1. Fit Global Temperature T & Energy tau strictly on val_calib
    vc_logits = predict_logits(model, vc_x, device)[:, :250]
    temp_t = fit_temperature(vc_logits, vc_y)
    vc_energy = compute_ood_scores(vc_logits, method="energy", temperature=1.0)
    tau_energy_95 = fit_tau_at_tpr(vc_energy, tpr_target=0.95)

    # 2. Predict logits on all test sets
    te_logits = predict_logits(model, te_x, device)[:, :250]
    tm_logits = predict_logits(model, tm_x, device)[:, :250]
    ood_logits = predict_logits(model, ood_x, device)[:, :250]
    scr_logits = predict_logits(model, scr_x, device)[:, :250]

    te_probs_raw = apply_temperature(te_logits, 1.0)
    te_probs_ts = apply_temperature(te_logits, temp_t)
    tm_probs_ts = apply_temperature(tm_logits, temp_t)
    ood_probs_raw = apply_temperature(ood_logits, 1.0)
    ood_probs_ts = apply_temperature(ood_logits, temp_t)
    scr_probs_raw = apply_temperature(scr_logits, 1.0)
    scr_probs_ts = apply_temperature(scr_logits, temp_t)

    # Top-1 & Top-5 accuracy on 250 classes
    top1 = float((te_logits.argmax(axis=1) == te_y).mean())
    top5 = float(np.any(np.argsort(te_logits, axis=1)[:, -5:] == te_y[:, None], axis=1).mean())
    top1_mixed = float((tm_logits.argmax(axis=1) == tm_y).mean())

    # Energy scores
    te_energy = compute_ood_scores(te_logits, method="energy")
    ood_energy = compute_ood_scores(ood_logits, method="energy")
    scr_energy = compute_ood_scores(scr_logits, method="energy")

    hard_mask = np.isin(ood_y, list(hard_ood_set))
    easy_mask = ~hard_mask

    # Game-centric metrics: Raw vs TS vs TS + Energy Gate
    gm_raw = compute_game_metrics(te_probs_raw, te_y, game_100_idx, hard_neg_map)
    gm_ts = compute_game_metrics(te_probs_ts, te_y, game_100_idx, hard_neg_map)
    gm_ts_gate = compute_game_metrics(te_probs_ts, te_y, game_100_idx, hard_neg_map, ood_scores=te_energy, tau=tau_energy_95)
    gm_mixed_ts = compute_game_metrics(tm_probs_ts, tm_y, game_100_idx, hard_neg_map)

    # RQ5: 250-way vs 100-logit masked renormalization on 100-class subset
    te_probs_masked100 = apply_temperature(te_logits[:, :100], temp_t)
    # Pad back to 250 cols for compute_game_metrics indexing
    masked_pad = np.zeros_like(te_probs_ts)
    masked_pad[:, :100] = te_probs_masked100
    gm_masked100 = compute_game_metrics(masked_pad, te_y, game_100_idx, hard_neg_map)

    # OOD separation & FBR
    ood_metrics = {
        "near_ood_hard": {
            "sep_msp": evaluate_ood_separation(compute_ood_scores(te_logits, "msp"), compute_ood_scores(ood_logits[hard_mask], "msp")),
            "sep_energy": evaluate_ood_separation(te_energy, ood_energy[hard_mask]),
            "fbr_raw": compute_ood_fbr(ood_probs_raw[hard_mask], game_100_idx),
            "fbr_ts": compute_ood_fbr(ood_probs_ts[hard_mask], game_100_idx),
            "fbr_ts_gate": compute_ood_fbr(ood_probs_ts[hard_mask], game_100_idx, ood_energy[hard_mask], tau_energy_95),
        },
        "near_ood_easy": {
            "sep_msp": evaluate_ood_separation(compute_ood_scores(te_logits, "msp"), compute_ood_scores(ood_logits[easy_mask], "msp")),
            "sep_energy": evaluate_ood_separation(te_energy, ood_energy[easy_mask]),
            "fbr_raw": compute_ood_fbr(ood_probs_raw[easy_mask], game_100_idx),
            "fbr_ts": compute_ood_fbr(ood_probs_ts[easy_mask], game_100_idx),
            "fbr_ts_gate": compute_ood_fbr(ood_probs_ts[easy_mask], game_100_idx, ood_energy[easy_mask], tau_energy_95),
        },
        "scribbles_disjoint": {
            "sep_msp": evaluate_ood_separation(compute_ood_scores(te_logits, "msp"), compute_ood_scores(scr_logits, "msp")),
            "sep_energy": evaluate_ood_separation(te_energy, scr_energy),
            "fbr_raw": compute_ood_fbr(scr_probs_raw, game_100_idx),
            "fbr_ts": compute_ood_fbr(scr_probs_ts, game_100_idx),
            "fbr_ts_gate": compute_ood_fbr(scr_probs_ts, game_100_idx, scr_energy, tau_energy_95),
        },
    }

    # Partial-stroke evaluation (25%, 50%, 75%, 100%)
    partial_records = json.loads((PROC_DIR / "partial_test_strokes.json").read_text())
    partial_res = {}
    for frac in [0.25, 0.50, 0.75, 1.00]:
        imgs, ys = [], []
        for rec in partial_records:
            im = render_strokes_to_64x64(rec["drawing"], max_time_frac=frac)
            if im is not None:
                imgs.append(im)
                ys.append(rec["label"])
        px = np.stack(imgs, axis=0)
        py = np.array(ys, dtype=np.int64)
        p_logits = predict_logits(model, px, device)[:, :250]
        p_probs_ts = apply_temperature(p_logits, temp_t)
        p_gm = compute_game_metrics(p_probs_ts, py, game_100_idx, hard_neg_map)
        partial_res[f"{int(frac * 100)}"] = {
            "top1_acc": float((p_logits.argmax(axis=1) == py).mean()),
            "target_ece_global_t": p_gm["target_ece"],
            "fbr_id_neg": p_gm["fbr_id_neg"],
            "tbr": p_gm["tbr"],
        }

    # Latency benchmark (GPU + CPU)
    lat_gpu = benchmark_latency(model, device) if device.type == "cuda" else {}
    size_mb = ckpt_path.stat().st_size / (1024 ** 2)

    out = {
        "run_id": run_id,
        "model_name": model_name,
        "loss_name": loss_name,
        "seed": seed,
        "size_mb": round(size_mb, 2),
        "temperature_T": round(temp_t, 4),
        "tau_energy_tpr95": round(tau_energy_95, 4),
        "top1_clean": round(top1, 4),
        "top5_clean": round(top5, 4),
        "top1_mixed": round(top1_mixed, 4),
        "game_metrics_raw": gm_raw,
        "game_metrics_ts": gm_ts,
        "game_metrics_ts_gate": gm_ts_gate,
        "game_metrics_mixed_ts": gm_mixed_ts,
        "rq5_masked100_ts": gm_masked100,
        "ood": ood_metrics,
        "partial_stroke": partial_res,
        "latency_gpu_fp16": lat_gpu,
    }

    out_path = RUNS_DIR / f"eval_{run_id}.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")

    # Generate colorful publication figures for this run
    img_idx, targets, z_bin, pair_type = build_target_pairs(te_y, game_100_idx, hard_neg_map)
    plot_reliability_diagram(
        {
            f"{model_name} (Uncalibrated)": (te_probs_raw[img_idx, targets], z_bin),
            f"{model_name} (+ Temp Scaling)": (te_probs_ts[img_idx, targets], z_bin),
        },
        FIG_DIR,
        name=f"reliability_{run_id}",
        title=f"Target-Conditional Reliability ({run_id})",
    )
    plot_score_densities(
        {
            "ID-Positive": te_probs_ts[img_idx[z_bin == 1], targets[z_bin == 1]],
            "ID-HardNeg": te_probs_ts[img_idx[pair_type == 2], targets[pair_type == 2]],
            "Near-OOD": ood_probs_ts[:, game_100_idx].max(axis=1),
            "Scribble": scr_probs_ts[:, game_100_idx].max(axis=1),
        },
        FIG_DIR,
        name=f"densities_{run_id}",
        title=f"Target Score Separation ({run_id})",
    )
    plot_partial_curves(
        [25, 50, 75, 100],
        {
            "Top-1 Accuracy": [partial_res[str(f)]["top1_acc"] for f in [25, 50, 75, 100]],
            "True Bonus Rate (TBR)": [partial_res[str(f)]["tbr"] for f in [25, 50, 75, 100]],
            "Target-ECE": [partial_res[str(f)]["target_ece_global_t"] for f in [25, 50, 75, 100]],
        },
        ylabel="Score / Rate",
        title=f"Partial-Stroke Trajectory ({run_id})",
        out_dir=FIG_DIR,
        name=f"partial_{run_id}",
    )

    print(
        f"[EVAL] {run_id} | Top1={top1*100:.2f}% | T={temp_t:.2f} | "
        f"Target-ECE: {gm_raw['target_ece']:.4f} -> {gm_ts['target_ece']:.4f} | "
        f"Scribble FBR-worst: {ood_metrics['scribbles_disjoint']['fbr_raw']['fbr_worst']*100:.1f}% -> "
        f"{ood_metrics['scribbles_disjoint']['fbr_ts_gate']['fbr_worst']*100:.1f}% | "
        f"Energy AUROC={ood_metrics['scribbles_disjoint']['sep_energy']['auroc']:.4f}",
        flush=True,
    )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, required=True)
    args = parser.parse_args()
    evaluate_checkpoint(args.ckpt)


if __name__ == "__main__":
    main()
