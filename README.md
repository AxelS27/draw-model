# Draw-Model: Target-Conditional Calibration & Anti-Scribble OOD for Sketch Games

Research repository for building, tuning, and benchmarking **target-calibrated, OOD-aware, and real-time sketch recognition models** for competitive AI-scored drawing games (*Draw It Right!*).

---

## 1. Research Framing

In *Draw It Right!*, the scoring engine asks **"is this the target prompt $y_t$?"** rather than *"what is this drawing?"*. Player scores (`0–1,000` points) scale directly with $p(y_t \mid x)$, and a **Precision bonus** triggers at $p(y_t \mid x) \ge 0.85$.

This project centers on:
- **Target-Conditional Calibration:** Evaluating $p(y_t \mid x)$ over an explicit `(image, target)` pairing protocol (`50%` Positive, `25%` Random Negative, `25%` Hard Negative) using **Target-ECE** and **Brier Score**.
- **Anti-Cheat / OOD Rejection:** Minimizing **False Bonus Rate** (`FBR-avg` across 100 game prompts and `FBR-worst` = $\max_t p(t \mid x) \ge 0.85$) under an explicit gating rule: $\text{Bonus}(x, y_t) = \mathbb{I}[p(y_t \mid x) \ge 0.85 \;\wedge\; S_{\text{OOD}}(x) \ge \tau]$, while preserving **True Bonus Rate (TBR)**.
- **Live Partial-Sketch Behavior:** Measuring Target-ECE and FBR at `25% / 50% / 75% / 100%` timestamp completion, comparing **Global $T$** vs **Completeness-Aware $T(c)$**.
- **Distractor Class Effect:** Testing whether training on `250` classes (`100` game + `150` distractors) improves target calibration over `100-logit masked renormalization` and production `best_quickdraw_yolo.pt`.

---

## 2. End-to-End Pipeline

```mermaid
flowchart LR
    A["Quick, Draw! .ndjson<br/>(250 ID + 95 Near-OOD Hard/Easy)"] --> B["Deterministic 1-Ch Renderer<br/>(64x64, pad=10, INTER_AREA)"]
    S1["Train-OOD<br/>(Bezier + Noise)"] --> B
    S2["Disjoint Test-OOD<br/>(Spirals/Text/Real Logs)"] --> B
    B --> C["Strict Splits<br/>Train / Val_HPO / Val_Calib / Test"]
    C --> D["Optuna HPO<br/>(CE on Val_HPO Subset)"]
    D --> E["Multi-Seed Factorial Training<br/>(3 Seeds, Stem-Adapted 64x64)"]
    E --> F["Post-Hoc Calib & OOD<br/>(T, T(c), tau at TPR95 on Val_Calib)"]
    F --> G["Stress Tests & Benchmark<br/>(Timestamp Partial, Paired Bootstrap, p50/p95)"]
    G --> H["Publication Figures<br/>(Colorful 300 DPI PNG + PDF)"]
```

---

## 3. Experimental Design & Hygiene

### Dataset (`250 ID + 95 Near-OOD + Disjoint Scribbles`)
- **Selection Policy (`recognized` flag):** `train / val_hpo / val_calib / test_clean` use Quick, Draw! drawings with `recognized == true` (explicitly documented as a selection limitation). We also report a **`test_mixed`** split containing natural `recognized == true/false` proportions.
- **In-Distribution (250 classes × 5,000 = 1,250,000 images):** Includes all **100** *Draw It Right!* production classes + **150** distractor Quick, Draw! classes.
  - `train`: `4,000` / class
  - `val_hpo`: `250` / class (Optuna HPO & early stopping only)
  - `val_calib`: `250` / class (fitting $T$, $T(c)$, and $\tau$ at `TPR@95` only — **no val double-dipping**)
  - `test_clean`: `500` / class (locked until final evaluation)
- **Near-OOD (95 remaining classes × 500 = 47,500 images):** Stratified **before training** via CLIP/WordNet text-embedding similarity into **Near-OOD-Hard** (~30 closest classes) and **Near-OOD-Easy** (~65 distant classes).
- **Far-OOD / Scribbles (Disjoint Generator Families):**
  - *Train-OOD* (for Outlier Exposure & Reject Class): random Bezier curves + Gaussian/uniform pixel noise.
  - *Test-OOD*: geometric spirals/grids, alphanumeric text, blank/dot canvases (+ optional human gameplay logs labeled by 2 independent annotators with Cohen's $\kappa$).

### Models & `64×64` Stem Fairness
All 4 architectures take **1-channel grayscale `(1, 64, 64)`** trained **from scratch** with **uniformly adapted stems** (`stride 2 → 1` on initial conv; initial `maxpool` removed on ResNet-18) so spatial resolution does not collapse to `2×2`:
1. **YOLOv8n-cls** (stem-adapted)
2. **MobileNetV3-Large** (stem-adapted)
3. **EfficientNet-B0** (stem-adapted)
4. **ResNet-18** (stem-adapted)

Production `best_quickdraw_yolo.pt` (100 classes) is evaluated using its **native preprocessing pipeline** (`800×500 → 64×64 BGR`). `250-class` models are evaluated on the 100-class subset under both **full 250-way softmax** and **100-logit masked renormalization**.

### Compute-Aware Training Protocol (`RTX 4060 Laptop 8GB`)
1. Run a **1-epoch timing benchmark** first to lock epoch count and batch size.
2. **Optuna HPO** runs on **Cross-Entropy (CE)** over a representative subset (`50 classes × 1,000 images` on `val_hpo`), and optimal `lr` / `weight_decay` transfer to `Label Smoothing` and `Focal Loss`.
3. **Factorial `{CE, LS, Focal} × {No TS, TS}`** runs across all **4 architectures** (`3` seeds: `42, 123, 2026`).
4. **Training-time OOD baselines** (`Outlier Exposure` and `(K+1) Reject Class`) run on the **top 2 architectures**.

### Statistical & Latency Reporting
- `mean ± std` across 3 seeds + **1,000-resample Paired Bootstrap 95% CI** on the same test samples for method comparisons.
- **p50 and p95 latency (ms)** for batch sizes `1, 10, 20, 40` on explicitly reported hardware (`RTX 4060 Laptop 8GB` & `CPU`) and runtimes (`PyTorch FP32/FP16`, `ONNX`).

---

## 4. Repository Structure

```text
draw-model/
├── pyproject.toml              # uv environment (PyTorch CUDA 12.4, timm, ultralytics, optuna)
├── README.md                   # Project overview & experimental protocol
├── RESEARCH_PROPOSAL.md        # Detailed paper framing, RQs & verified references
├── configs/
│   └── default.yaml            # Dataset, split, HPO, training & calibration configs
├── data/
│   ├── game_100_classes.json   # 100 production classes from draw-it-right
│   ├── classes_250_id.json     # 250 ID classes + CLIP/WordNet hard-negative map
│   ├── classes_95_ood.json     # 95 Near-OOD classes (Hard + Easy)
│   └── processed/              # Rendered 64x64 uint8 splits (gitignored)
├── src/
│   ├── data/
│   │   ├── prepare_dataset.py  # Streaming Quick, Draw! .ndjson downloader (recognized true/false)
│   │   └── scribbles.py        # Disjoint Train-OOD & Test-OOD generators + timestamp slicer
│   ├── models/
│   │   └── factory.py          # Stem-adapted 1-ch 64x64 wrappers (YOLOv8n, MobileNetV3, EfficientNet-B0, ResNet-18)
│   ├── calibration/
│   │   └── metrics.py          # Pairwise (x, y_t) Target-ECE, Brier, TBR/FBR-avg/worst, Global T & T(c)
│   ├── ood/
│   │   └── detector.py         # MSP, MaxLogit, Energy Score, OE, Reject Class, gating rule, AUROC/FPR@95
│   ├── viz/
│   │   └── plots.py            # Colorful publication-grade plots (300 DPI PNG + PDF)
│   ├── tune.py                 # Optuna HPO on val_hpo
│   ├── train.py                # Multi-seed + factorial training pipeline
│   └── evaluate.py             # Test eval, timestamp partial-stroke, paired bootstrap & p50/p95 latency
└── results/
    ├── runs/                   # Per-seed JSON metrics & logs
    └── figures/                # Colorful paper-ready diagrams & charts
```

---

## 5. Planned Publication Figures (`results/figures/`)
All figures use a **high-contrast, colorblind-safe vibrant palette** at **300 DPI** (`.png` + vector `.pdf`):
1. **Target-Conditional Reliability Diagrams** (Before vs After TS across `{CE, LS, Focal}` on `(x, y_t)` pairs).
2. **Target Score & Energy Density Plots** (`ID-Positive`, `ID-Hard-Negative`, `Near-OOD-Hard/Easy`, and `Scribbles`, marking the `0.85` bonus line and `tau`).
3. **Timestamp Partial-Sketch Curves** (`Target-ECE` and `FBR` at `25% → 50% → 75% → 100%` for Global $T$ vs $T(c)$).
4. **Pareto Frontier** (`FBR-worst` / `Target-ECE` vs `p95` Batch Latency in ms, sized by model footprint MB).
5. **Distortion & Sabotage Heatmap** (Invariance vs graceful confidence degradation).
