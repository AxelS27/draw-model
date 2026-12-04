# Beyond Top-1 Accuracy: Target-Conditional Calibration, Partial-Sketch Behavior, and Anti-Scribble OOD Detection in AI-Scored Sketch Games

---

## Abstract

Real-time multiplayer drawing games such as *Draw It Right!* increasingly deploy neural sketch classifiers as automated judges. Unlike conventional classification—which asks *"what is this drawing?"*—AI-scored games ask **"is this the requested target prompt $y_t$?"**, awarding continuous points (`0–1,000`) directly from the target class probability $p(y_t \mid x)$ and triggering bonus multipliers at fixed thresholds (e.g., $p(y_t \mid x) \ge 0.85$). Under this paradigm, top-1 accuracy alone is insufficient: uncalibrated softmax probabilities distort score fairness, closed-world assumptions allow random scribbles or out-of-distribution (OOD) drawings to trigger *False Bonuses*, and live guessing exposes models to incomplete strokes.

We present a systematic empirical study across **250 in-distribution (ID) Quick, Draw! categories** (`1,250,000` sketches including all `100` production *Draw It Right!* prompts plus `150` distractor classes), **95 Near-OOD categories** stratified into *Hard* and *Easy* subsets, and **disjoint Train/Test scribble generators**. Using uniformly stem-adapted `64×64` 1-channel architectures (`YOLOv8n-cls`, `MobileNetV3-Large`, `EfficientNet-B0`, `ResNet-18`) tuned via Optuna on a strictly isolated `val_hpo` split and calibrated on a separate `val_calib` split, we uncover four key findings:
1. **Production Gap:** Replacing the unadapted 100-class production `YOLOv8-cls` (`66.21%` Top-1, `0.2159` Target-ECE, `1.07%` Scribble `FBR-worst`) with our stem-adapted 250-class models raises Top-1 accuracy to **`85.18%`** (`ResNet-18`) and **`84.90%`** (`EfficientNet-B0`), cuts Target-ECE by **nearly 3×** (`0.0787–0.0796`), and reduces disjoint scribble `FBR-worst` to **`0.00%–0.03%`** while maintaining **`4.87–6.45 ms`** `p95` latency for 40-player batches on an RTX 4060 GPU.
2. **Multiclass TS vs. Target-Conditional Scoring:** Standard multiclass NLL Temperature Scaling (`T = 1.08–1.29`) reduces scribble `FBR-worst` to near-zero, but consistently *increases* binary Target-ECE on 50/25/25 `(image, target)` pairs (e.g., `0.0796 → 0.0892` for `ResNet-18`), revealing a mismatch between multiclass NLL calibration and target-conditional game scoring.
3. **Calibration–OOD Trade-off & Outlier Exposure:** On `YOLOv8n-cls`, *Label Smoothing* and *Focal Loss* degrade Energy-based scribble separation (`0.5822 → 0.5219 / 0.5038`), whereas **Outlier Exposure** lifts disjoint scribble **MSP AUROC to `0.9099`** and **Energy AUROC to `0.7043`** (`+12.2%`) with `0.01%` `FBR-worst`, and a `(K+1)` Reject Class achieves **`0.00%`** `FBR-worst`.
4. **Distractor Absorption & Sabotage Degradation:** Training with `150` extra distractor classes (`250-way`) cuts Hard-Negative False Bonus Rate by **26×** compared to `100-logit` masked renormalization (`0.20%` vs `5.31%`). Under game distortions, GPU-side sketch augmentation yields near-perfect invariance to horizontal flips and `±12°` jitter (`< 0.1%` drop) while exhibiting proportional *graceful confidence degradation* under `180°` upside-down rotation (`~34%` acc, `~30%` mean confidence) and `50%` Ghost Ink dropout (`~2–3%` acc and confidence).

---

## 1. Introduction

Free-hand sketch recognition has matured from early bag-of-features models on 250-category datasets (Eitz et al., 2012) to deep neural architectures (Yu et al., 2015; Ha & Eck, 2018). Today, lightweight sketch classifiers power interactive multiplayer games such as *Draw It Right!*, where 2–40 players simultaneously draw a shared secret prompt and receive live AI feedback plus final scores.

Crucially, **AI-scored games invert the standard classification objective**. Rather than asking *"which class $k$ maximizes $p(k \mid x)$?"*, the game engine asks **"does sketch $x$ match the requested prompt $y_t$?"**. In *Draw It Right!*, up to `1,000` points scale linearly with `targetConfidence` $= p(y_t \mid x)$, and a **Precision bonus** triggers whenever $p(y_t \mid x) \ge 0.85$. This creates three failure modes rarely addressed in standard sketch benchmarks:
1. **Target-Conditional Miscalibration:** Modern neural networks are overconfident (Guo et al., 2017), and top-label ECE does not measure whether $p(y_t \mid x)$ is calibrated across both matching and non-matching `(sketch, prompt)` pairs.
2. **Closed-World Anti-Cheat Vulnerability:** Because softmax probabilities sum to 1 across $K$ closed classes, intentional scribbles, geometric patterns, text, or out-of-domain sketches can trigger $p(y_t \mid x) \ge 0.85$ (**False Bonus Rate**).
3. **Partial-Stroke & Distortion Behavior:** During live play, the model scores incomplete sketches and canvas sabotage modes (*Mirror*, *Shake*, *Upside Down*, *Ghost Ink*) under strict batch-40 real-time latency budgets.

We formalize this problem around **five research questions**:
- **RQ1:** How do four lightweight, stem-adapted `64×64` architectures compare on Target-ECE, Brier score, True/False Bonus Rates, and batch-40 latency?
- **RQ2:** How do training-time calibration methods (`CE`, `Label Smoothing`, `Focal Loss`) interact with post-hoc Temperature Scaling on both Target-ECE and OOD separation?
- **RQ3:** How do post-hoc OOD detectors (`MSP`, `Energy Score`) compare against training-time **Outlier Exposure** (Hendrycks et al., 2019) and a **`(K+1)` Reject Class** on stratified Near-OOD and disjoint Far-OOD scribbles?
- **RQ4:** How does calibration evolve across `25% / 50% / 75% / 100%` stroke completion, and does completeness-aware temperature $T(c)$ outperform global $T$?
- **RQ5:** Does training with `150` extra distractor classes (`250-way`) absorb OOD probability mass and improve target anti-cheat safety over `100-logit` masked renormalization?

---

## 2. Related Work

- **Sketch Recognition:** Eitz et al. (2012) established the 250-category TU-Berlin human sketch benchmark; Yu et al. (2015) introduced *Sketch-a-Net* tailored to sparse line drawings; Ha & Eck (2018) popularized Google's *Quick, Draw!* vector dataset.
- **Confidence Calibration:** Guo et al. (2017) demonstrated modern CNN overconfidence and introduced *Temperature Scaling* and *ECE*. Müller et al. (2019) analyzed *Label Smoothing*'s regularizing effect on calibration and penultimate representations.
- **OOD Detection:** Hendrycks & Gimpel (2017) proposed *Maximum Softmax Probability (MSP)* as a baseline; Hendrycks et al. (2019) introduced *Outlier Exposure (OE)* using disjoint auxiliary outliers; Liu et al. (2020) proposed *Energy-based OOD detection* directly on logits.

---

## 3. Methodology & Experimental Protocol

### 3.1 Dataset, Selection Policy & Zero-Leakage Splits
Using Google *Quick, Draw!* simplified `.ndjson` streams (345 categories total), we render strokes deterministically to `64×64` 1-channel white-on-black images matching *Draw It Right!*'s production preprocessing (`800×500` canvas, bounding-box crop with `pad=10`, `cv2.INTER_AREA`):
- **In-Distribution (250 classes × 5,000 = `1,250,000` images, `recognized == true`):** All `100` production *Draw It Right!* prompts (`indices 0..99`) plus `150` distractor classes (`100..249`).
  - `train`: `4,000`/class (`1,000,000`)
  - `val_hpo`: `250`/class (`62,500`) — strictly for Optuna HPO and best-checkpoint selection
  - `val_calib`: `250`/class (`62,500`) — strictly for fitting Temperature $T$ and OOD gate $\tau$ at `TPR@95` (**no validation double-dipping**)
  - `test_clean`: `500`/class (`125,000`, `recognized == true`)
  - `test_mixed`: `400` recognized + up to `100` unrecognized per class (evaluates natural uncurated gameplay quality)
- **Near-OOD (95 remaining classes × 500 = `47,500` images):** Stratified *prior to training* via normalized `16×16` visual prototype cosine similarity into **Near-OOD-Hard** (`30` closest classes) and **Near-OOD-Easy** (`65` furthest classes) to prevent circular stratification.
- **Disjoint Far-OOD Scribbles:** *Train-OOD* (`20,000` samples for OE and Reject Class: cubic Bezier curves + sparse pixel noise) is strictly disjoint from *Test-OOD* (`10,000` samples: geometric spirals, hatch grids, alphanumeric text, near-blank dots).

### 3.2 Target-Conditional Pairing & Game Metrics
For every evaluation on ID sets, we construct explicit `(image, target)` pairs $(x, y_t, z)$ with $y_t$ always drawn from the `100` game prompts and fixed `50% : 25% : 25%` ratios:
- **Positive ($z=1$, 50%):** $(x \in \text{class } t,\ y_t = t)$
- **Random Negative ($z=0$, 25%):** $(x \in \text{class } j,\ y_t \neq j)$
- **Hard Negative ($z=0$, 25%):** $(x \in \text{class } j,\ y_t = c_{\text{conf}}(j))$ from pre-training prototype similarity.

We report **Target-Conditional ECE** (binary ECE on $p(y_t \mid x)$ vs $z$), **Brier Score**, **True Bonus Rate (TBR)**, **ID Hard-Negative FBR**, and for OOD/scribble sets both **`FBR-avg`** (mean across 100 prompts) and **`FBR-worst`** ($\max_{t \in \text{Game-100}} p(t \mid x) \ge 0.85$).

### 3.3 Fair `64×64` Stem Adaptation, HPO & Training
Standard ImageNet stems downsample `32×`, collapsing `64×64` inputs to `2×2` feature maps. We uniformly adapt the initial stem of all four architectures (`YOLOv8n-cls`, `MobileNetV3-Large`, `EfficientNet-B0`, `ResNet-18`) to `in_channels=1`, `stride=1` so all terminate at `4×4` spatial resolution before global pooling. Hyperparameters (`lr`, `weight_decay`, `batch_size`) are tuned per architecture via Optuna TPE (`val_hpo` NLL on a `50 × 1,000` subset). All models train for `12` epochs from scratch with `AdamW`, cosine annealing, AMP FP16, and vectorized GPU-side sketch augmentation (50% h-flip, `±10°` rotation, `±6%` shift, `0.90–1.10` scale, `0.85–1.15` ink intensity). For **Outlier Exposure**, ID and OOD batches are concatenated in a single forward pass to prevent BatchNorm running-statistic corruption.

---

## 4. Experimental Results

### 4.1 Main Benchmark Across Architectures & Methods (RQ1, RQ2, RQ3)

| Model / Method | Top-1 (Clean) | Top-1 (Mixed) | $T$ | Target-ECE (Raw → TS) | TBR (TS) | ID Hard-Neg FBR | Scribble `FBR-worst` (TS) | MSP AUROC (Scribble) | Energy AUROC (Scribble) | `p95` Lat bs=40 | Size |
| --- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `prod_yolo100 (baseline)` | `66.21%` | — | `1.00` | `0.2159 → 0.2159` | `32.9%` | `0.24%` | `1.07%` | `0.8067` | — | — | `3.07 MB` |
| **`resnet18_ce`** | **`85.18%`** | **`73.78%`** | `1.21` | `0.0796 → 0.0892` | **`68.0%`** | `0.18%` | `0.02%` | `0.8738` | `0.7104` | `6.45 ms` | `43.17 MB` |
| **`efficientnet_b0_ce`** | `84.90%` | `73.33%` | `1.29` | **`0.0787`** → `0.0906` | `67.4%` | `0.18%` | `0.07%` | `0.8041` | `0.7868` | `18.62 ms` | `16.79 MB` |
| **`yolov8n_cls_ce`** | `84.68%` | `73.03%` | `1.12` | `0.0863 → 0.0924` | `66.7%` | `0.17%` | `0.03%` | `0.8706` | `0.5822` | **`4.87 ms`** | **`6.79 MB`** |
| **`mobilenetv3_large_ce`** | `83.64%` | `72.04%` | `1.29` | `0.0846 → 0.0970` | `65.8%` | `0.15%` | `0.35%` | `0.8173` | **`0.8263`** | `13.02 ms` | `17.45 MB` |
| `yolov8n_cls_oe` *(OE)* | `84.09%` | `72.47%` | `1.08` | `0.0934 → 0.0978` | `65.7%` | `0.18%` | `0.01%` | **`0.9099`** | `0.7043` | `5.81 ms` | `6.79 MB` |
| `yolov8n_cls_reject` *(K+1)* | `84.57%` | `72.86%` | `1.12` | `0.0871 → 0.0934` | `66.2%` | `0.18%` | **`0.00%`** | `0.8523` | `0.5994` | `5.64 ms` | `6.79 MB` |
| `yolov8n_cls_label_smoothing` | `84.53%` | `72.87%` | `0.75` | `0.1390 → 0.0894` | `70.3%` | `0.25%` | `0.80%` | `0.8117` | `0.5219` | `6.93 ms` | `6.79 MB` |
| `yolov8n_cls_focal` | `84.09%` | `72.49%` | `0.83` | `0.1181 → 0.1028` | `60.2%` | `0.08%` | `0.14%` | `0.8804` | `0.5038` | `5.48 ms` | `6.79 MB` |

- **Paired Bootstrap 95% CI (1,000 resamples on identical test pairs, Brier Score):** `ResNet-18` significantly outperforms `YOLOv8n-cls` (`Δ = -0.0030`, 95% CI `[-0.0038, -0.0021]`) and `MobileNetV3-Large` (`Δ = -0.0057`, 95% CI `[-0.0068, -0.0047]`), while matching `EfficientNet-B0` (`Δ = -0.0003`, 95% CI `[-0.0013, +0.0006]`) at **2.9× lower latency** (`6.45 ms` vs `18.62 ms`).
- **Figures:**
  - ![Pareto Frontier](results/figures/pareto_accuracy_latency.png)
  - ![Factorial Summary](results/figures/factorial_summary_yolov8n_cls.png)
  - ![Multi-Model Reliability](results/figures/fig_multi_reliability.png)

### 4.2 Distractor Class Effect (RQ5)
On `yolov8n_cls_ce`, renormalizing logits to only the `100` game classes (`100-masked`) lowers Target-ECE (`0.0863 → 0.0391`) and raises TBR (`69.8% → 84.0%`), **but causes ID Hard-Negative FBR to surge 26×** (`0.20% → 5.31%`). Retaining all `150` distractor classes acts as a natural probability sink for off-target sketches.

### 4.3 Partial-Stroke Calibration: Global $T$ vs. Completeness-Aware $T(c)$ (RQ4)
Across `25% / 50% / 75% / 100%` stroke completion, multiclass NLL optimal temperature $T(c)$ rises sharply on early strokes (`ResNet-18`: `3.57 → 2.15 → 1.50 → 1.19`; `YOLOv8n-cls`: `3.76 → 2.08 → 1.40 → 1.10`). However, softening logits further with $T(c)$ slightly increases binary Target-ECE at `50%` (`0.415 → 0.444`), confirming that multiclass NLL temperature scaling does not directly optimize binary target-conditional scoring.
- ![Partial Stroke Trajectory](results/figures/fig_partial_global_vs_tc.png)

### 4.4 Game Distortion & Sabotage Robustness
All four models demonstrate near-exact invariance to `H-Flip` (`±0.05%`) and `Jitter ±12°` (`±0.1%`), while degrading gracefully under severe sabotage (`Upside Down 180°`: `~34%` acc with `~30%` mean confidence; `Ghost Ink 50%`: `~2–3%` acc with `~2–3%` mean confidence) rather than producing overconfident false scores.
- ![Distortion Robustness Heatmap](results/figures/fig_distortion_heatmap.png)

---

## 5. Discussion & Limitations
- **Practical Deployment Recommendation:** For *Draw It Right!*, **`YOLOv8n-cls + Outlier Exposure`** (`6.79 MB`, `5.81 ms` batch-40 `p95`, `0.9099` scribble MSP AUROC, `0.01%` `FBR-worst`) offers the best real-time edge efficiency, while **`ResNet-18`** (`85.18%` Top-1, `6.45 ms`) maximizes accuracy on GPU servers.
- **Limitations:** (1) Training and clean evaluation filter `recognized == true` (assigned by Google's recognizer), which introduces selection bias; we partially mitigate this by reporting `test_mixed` (`~73%` Top-1). (2) Main runs use `seed=42` with paired bootstrap CIs across `125,000` test samples; extending to multi-seed (`123, 2026`) runs will further tighten variance estimates. (3) Anti-cheat validation currently relies on disjoint synthetic scribble families; collecting an IRB/ToS-compliant human gameplay scribble set with multi-annotator Cohen's $\kappa$ remains valuable future work.

---

## References
See [references.bib](references.bib) for full BibTeX entries (Eitz et al., 2012; Yu et al., 2015; Hendrycks & Gimpel, 2017; Guo et al., 2017; Ha & Eck, 2018; Hendrycks et al., 2019; Müller et al., 2019; Liu et al., 2020).
