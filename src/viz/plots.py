"""Colorful publication-grade figures (300 DPI PNG + vector PDF) for the paper."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# Vibrant, colorblind-safe Okabe-Ito + Tableau-inspired palette
PALETTE = {
    "YOLOv8n-cls": "#0072B2",       # Rich Blue
    "MobileNetV3-Large": "#E69F00", # Vivid Amber
    "EfficientNet-B0": "#009E73",   # Emerald Teal
    "ResNet-18": "#D55E00",         # Vermilion Orange
    "CE": "#4C72B0",
    "Label Smoothing": "#DD8452",
    "Focal Loss": "#55A868",
    "Outlier Exposure": "#8172B3",
    "ID-Positive": "#009E73",
    "ID-HardNeg": "#E69F00",
    "Near-OOD": "#0072B2",
    "Scribble": "#D55E00",
}


def setup_pub_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "legend.frameon": True,
        "legend.framealpha": 0.92,
    })


def save_fig(fig: plt.Figure, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_reliability_diagram(
    curves: dict[str, tuple[np.ndarray, np.ndarray]],
    out_dir: Path,
    name: str = "reliability_target",
    title: str = "Target-Conditional Reliability Diagram",
) -> None:
    """Plot colorful reliability curves with shaded calibration gap vs perfect diagonal."""
    setup_pub_style()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="#333333", linewidth=1.8, label="Perfect Calibration")

    fallback = sns.color_palette("husl", len(curves))
    for idx, (label, (probs, z_bin)) in enumerate(curves.items()):
        bins = np.linspace(0, 1, 16)
        confs, accs = [], []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
            if m.sum() > 0:
                confs.append(probs[m].mean())
                accs.append(z_bin[m].mean())
        confs_a, accs_a = np.array(confs), np.array(accs)
        color = PALETTE.get(label, fallback[idx])
        ax.plot(confs_a, accs_a, "o-", linewidth=2.3, markersize=5.5, color=color, label=label)
        ax.fill_between(confs_a, confs_a, accs_a, color=color, alpha=0.12)

    ax.axvline(0.85, color="#CC79A7", linestyle=":", linewidth=1.6, label="Precision Bonus (0.85)")
    ax.set_xlabel("Predicted Target Probability $p(y_t \\mid x)$")
    ax.set_ylabel("Empirical Target Match Rate")
    ax.set_title(title)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="upper left")
    save_fig(fig, out_dir, name)


def plot_score_densities(
    distributions: dict[str, np.ndarray],
    out_dir: Path,
    name: str = "score_densities",
    xlabel: str = "Target Probability $p(y_t \\mid x)$",
    title: str = "Score Distributions Across ID & OOD Sets",
    threshold: float | None = 0.85,
) -> None:
    """Plot vibrant overlapping KDE distributions."""
    setup_pub_style()
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    fallback = sns.color_palette("Set2", len(distributions))
    for idx, (label, vals) in enumerate(distributions.items()):
        color = PALETTE.get(label, fallback[idx])
        sns.kdeplot(vals, ax=ax, fill=True, alpha=0.32, linewidth=2.2, color=color, label=label, clip=(0, 1) if "Probability" in xlabel else None)
    if threshold is not None:
        ax.axvline(threshold, color="#B22222", linestyle="--", linewidth=1.8, label=f"Threshold ({threshold:.2f})")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.legend()
    save_fig(fig, out_dir, name)


def plot_partial_curves(
    fractions: list[int],
    series: dict[str, list[float]],
    ylabel: str,
    title: str,
    out_dir: Path,
    name: str,
) -> None:
    """Plot colorful partial-stroke trajectory curves (25% -> 100%)."""
    setup_pub_style()
    fig, ax = plt.subplots(figsize=(6.8, 4.8))
    fallback = sns.color_palette("viridis", len(series))
    for idx, (label, vals) in enumerate(series.items()):
        color = PALETTE.get(label, fallback[idx])
        ax.plot(fractions, vals, "o-", linewidth=2.4, markersize=7, color=color, label=label)
    ax.set_xticks(fractions)
    ax.set_xticklabels([f"{f}%" for f in fractions])
    ax.set_xlabel("Stroke Completion (% of Drawing Time)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    save_fig(fig, out_dir, name)


def plot_pareto_frontier(
    points: list[dict],
    x_key: str,
    y_key: str,
    xlabel: str,
    ylabel: str,
    title: str,
    out_dir: Path,
    name: str = "pareto_frontier",
) -> None:
    """Plot colorful scatter Pareto frontier sized by model MB."""
    setup_pub_style()
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for pt in points:
        label = pt["label"]
        color = PALETTE.get(label, "#0072B2")
        size = max(80, pt.get("size_mb", 5.0) * 35)
        ax.scatter(pt[x_key], pt[y_key], s=size, color=color, alpha=0.85, edgecolors="#222222", linewidth=1.2)
        ax.annotate(label, (pt[x_key], pt[y_key]), textcoords="offset points", xytext=(8, 6), fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    save_fig(fig, out_dir, name)
