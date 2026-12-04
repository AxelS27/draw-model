"""Aggregate all eval_*.json runs into publication-ready Markdown tables and colorful multi-model figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from src.viz.plots import PALETTE, plot_pareto_frontier, save_fig, setup_pub_style

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "runs"
FIG_DIR = ROOT / "results" / "figures"


def load_evals() -> list[dict]:
    items = []
    for p in sorted(RUNS_DIR.glob("eval_*.json")):
        if p.name == "eval_prod_yolo100.json":
            continue
        items.append(json.loads(p.read_text(encoding="utf-8")))
    return items


def build_summary_table(evals: list[dict]) -> str:
    lines = [
        "# Experimental Results Summary\n",
        "| Run ID | Top-1 (Clean) | Top-1 (Mixed) | T | Target-ECE (Raw -> TS) | TBR (TS) | ID Hard-Neg FBR | Scribble FBR-worst (TS) | MSP AUROC (Scribble) | Energy AUROC (Scribble) | p95 Lat bs=40 (ms) | Size (MB) |",
        "| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    prod_path = RUNS_DIR / "eval_prod_yolo100.json"
    if prod_path.exists():
        pr = json.loads(prod_path.read_text(encoding="utf-8"))
        lines.append(
            f"| `prod_yolo100 (baseline)` | {pr['top1_game100']*100:.2f}% | — | {pr['temperature_T']:.2f} | "
            f"{pr['game_metrics_raw']['target_ece']:.4f} -> {pr['game_metrics_ts']['target_ece']:.4f} | "
            f"{pr['game_metrics_ts']['tbr']*100:.1f}% | {pr['game_metrics_ts']['fbr_id_hard_neg']*100:.2f}% | "
            f"{pr['scribbles_disjoint']['fbr_ts']['fbr_worst']*100:.2f}% | {pr['scribbles_disjoint']['sep_msp']['auroc']:.4f} | — | — | {pr['size_mb']:.2f} |"
        )

    for e in evals:
        lat = e.get("latency_gpu_fp16", {}).get("bs_40", {}).get("p95_ms", 0.0)
        lines.append(
            f"| `{e['run_id']}` | {e['top1_clean']*100:.2f}% | {e['top1_mixed']*100:.2f}% | {e['temperature_T']:.2f} | "
            f"{e['game_metrics_raw']['target_ece']:.4f} -> {e['game_metrics_ts']['target_ece']:.4f} | "
            f"{e['game_metrics_ts']['tbr']*100:.1f}% | {e['game_metrics_ts']['fbr_id_hard_neg']*100:.2f}% | "
            f"{e['ood']['scribbles_disjoint']['fbr_ts']['fbr_worst']*100:.2f}% | "
            f"{e['ood']['scribbles_disjoint']['sep_msp']['auroc']:.4f} | "
            f"{e['ood']['scribbles_disjoint']['sep_energy']['auroc']:.4f} | "
            f"{lat:.2f} | {e['size_mb']:.2f} |"
        )
    return "\n".join(lines) + "\n"


def plot_factorial_bars(evals: list[dict], model_name: str = "yolov8n_cls") -> None:
    sub = [e for e in evals if e["model_name"] == model_name]
    if len(sub) < 2:
        return
    setup_pub_style()
    labels = [e["loss_name"].upper() for e in sub]
    ece_raw = [e["game_metrics_raw"]["target_ece"] for e in sub]
    ece_ts = [e["game_metrics_ts"]["target_ece"] for e in sub]
    auroc_en = [e["ood"]["scribbles_disjoint"]["sep_energy"]["auroc"] for e in sub]
    auroc_msp = [e["ood"]["scribbles_disjoint"]["sep_msp"]["auroc"] for e in sub]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(labels))
    w = 0.36

    axes[0].bar(x - w / 2, ece_raw, w, label="Uncalibrated (Raw)", color="#0072B2", alpha=0.9)
    axes[0].bar(x + w / 2, ece_ts, w, label="+ Temp Scaling", color="#E69F00", alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].set_ylabel("Target-Conditional ECE (lower is better)")
    axes[0].set_title(f"Calibration Factorial ({model_name})")
    axes[0].legend()

    axes[1].bar(x - w / 2, auroc_msp, w, label="MSP AUROC", color="#009E73", alpha=0.9)
    axes[1].bar(x + w / 2, auroc_en, w, label="Energy AUROC", color="#D55E00", alpha=0.9)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15)
    axes[1].set_ylabel("Disjoint Scribble AUROC (higher is better)")
    axes[1].set_ylim(0.4, 1.02)
    axes[1].set_title(f"Anti-Scribble OOD Separation ({model_name})")
    axes[1].legend()

    save_fig(fig, FIG_DIR, f"factorial_summary_{model_name}")


def main() -> None:
    evals = load_evals()
    if not evals:
        print("No eval_*.json files found yet.")
        return

    table_md = build_summary_table(evals)
    out_md = ROOT / "results" / "paper_tables.md"
    out_md.write_text(table_md, encoding="utf-8")
    print(f"Wrote {out_md} ({len(evals)} runs)")

    plot_factorial_bars(evals, model_name="yolov8n_cls")

    # Pareto frontier across all CE runs
    ce_runs = [e for e in evals if e["loss_name"] == "ce"]
    if len(ce_runs) >= 2:
        pts = [
            {
                "label": e["model_name"],
                "lat_p95": e["latency_gpu_fp16"]["bs_40"]["p95_ms"],
                "top1": e["top1_clean"] * 100.0,
                "size_mb": e["size_mb"],
            }
            for e in ce_runs
        ]
        plot_pareto_frontier(
            pts,
            x_key="lat_p95",
            y_key="top1",
            xlabel="Batch-40 p95 Latency (ms, RTX 4060 FP16)",
            ylabel="Top-1 Accuracy on 250 Classes (%)",
            title="Accuracy vs Real-Time Latency Pareto Frontier",
            out_dir=FIG_DIR,
            name="pareto_accuracy_latency",
        )


if __name__ == "__main__":
    main()
