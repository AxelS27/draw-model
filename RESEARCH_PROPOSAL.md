# Rancangan Riset & Paper: Target-Conditional Calibration & Anti-Scribble OOD untuk *Draw It Right!*

## 1. Ide Judul Paper
- *"Beyond Top-1 Accuracy: Target-Conditional Calibration, Partial-Sketch Behavior, and Anti-Scribble OOD Detection in AI-Scored Sketch Games"*

---

## 2. Latar Belakang & Masalah (*Problem Statement*)

Pada game menggambar real-time seperti *Draw It Right!*, model *sketch recognition* berperan sebagai juri otomatis. Berbeda dengan klasifikasi standar yang menanyakan **"ini gambar apa?"** ($\arg\max_k p(k \mid x)$), pertanyaan di game adalah **"apakah ini gambar target $y_t$?"** — skor pemain (`0–1.000` poin) dihitung langsung dari $p(y_t \mid x)$, dan bonus **Precision** dipicu apabila $p(y_t \mid x) \ge 0.85$.

Tiga celah teknis utama yang menjadi fokus paper ini:
1. **Mis-kalibrasi Target-Conditional ($p(y_t \mid x)$):**
   Top-label ECE tidak mencerminkan keandalan skor pada pasangan $(x, y_t)$ (termasuk saat pemain menggambar kelas yang salah atau mirip). Model *softmax* cenderung *overconfident*, sehingga memicu bonus `>= 0.85` terlalu mudah.
2. **Ancaman Anti-Cheat (False Bonus pada Scribble & Near-OOD):**
   Model *closed-world* memaksa total probabilitas $= 1.0$. Coretan acak (*scribble*) atau gambar kelas lain berisiko mendapat $p(y_t \mid x) \ge 0.85$ (**False Bonus**), membuka celah eksploitasi skor.
3. **Overconfidence pada Sketsa Parsial (*Live Guessing*):**
   Model yang di-fit atau dievaluasi hanya pada gambar selesai cenderung tidak terkalibrasi ketika menerima goresan yang baru selesai `25%–75%` berdasarkan waktu menggambar.

---

## 3. Pertanyaan Penelitian (*Research Questions*)
1. **RQ1 (Target-Conditional Calibration & FBR):** Bagaimana tingkat **Target-ECE**, **Brier Score**, **True Bonus Rate (TBR)**, dan **False Bonus Rate (`FBR-avg` & `FBR-worst`)** pada 4 arsitektur ringan (`YOLOv8n-cls`, `MobileNetV3-Large`, `EfficientNet-B0`, `ResNet-18`) dengan stem `64×64` yang setara?
2. **RQ2 (Faktorial Kalibrasi):** Bagaimana interaksi `{CE, Label Smoothing, Focal Loss} × {Tanpa TS, Dengan TS}` terhadap **Target-ECE** dan sinyal **OOD**?
3. **RQ3 (OOD & Outlier Exposure):** Seberapa efektif metode post-hoc (`MSP`, `MaxLogit`, `Energy Score` dengan gating rule eksplisit) dibandingkan baseline training-time (**Outlier Exposure** & **Kelas Reject $(K+1)$**) pada **Near-OOD-Hard**, **Near-OOD-Easy**, dan **Disjoint Far-OOD**?
4. **RQ4 (Partial-Stroke & Completeness-Aware Temperature):** Bagaimana **Target-ECE** dan **FBR** berubah pada kelengkapan waktu `25% / 50% / 75% / 100%`, dan apakah **Completeness-Aware Temperature $T(c)$** mengungguli **Global $T$**?
5. **RQ5 (Efek Kelas Distraktor):** Apakah melatih dengan **150 kelas distraktor ekstra** (`250-way`) menyerap massa probabilitas OOD dan memperbaiki kalibrasi target serta menurunkan `FBR` pada **100 kelas produksi** dibanding `100-logit masked renormalization` dan `best_quickdraw_yolo.pt`?

---

## 4. Definisi Metrik & Protokol Pasangan $(x, y_t)$ *(Kunci Sebelum Implementasi)*

### 4.1 Protokol Pasangan `(gambar, target)` pada ID Test Set
Karena evaluasi berbasis pertanyaan *"apakah ini target $y_t$?"*, setiap evaluasi **Target-ECE** dan **Brier Score** menggunakan pasangan eksplisit $(x, y_t, z)$ dengan label biner $z = \mathbb{I}[\text{label}(x) = y_t]$ dan proporsi tetap **50% Positif : 25% Negatif Acak : 25% Negatif Sulit**:
- **Positif ($z = 1$, 50%):** $(x \text{ dari kelas } t,\ y_t = t)$
- **Negatif Acak ($z = 0$, 25%):** $(x \text{ dari kelas } j,\ y_t = t \neq j \text{ acak})$
- **Negatif Sulit ($z = 0$, 25%):** $(x \text{ dari kelas } j,\ y_t = c_{\text{conf}}(j))$, di mana $c_{\text{conf}}(j)$ adalah kelas ID paling dekat secara semantik/visual menurut **embedding teks CLIP/WordNet** (independen dari model yang diuji).

### 4.2 Metrik Game-Centric & Anti-Cheat
- **Target-Conditional ECE** (juga dapat dinyatakan dalam skala poin `Target-ECE × 1.000` — tidak memakai `Score MAE` terpisah yang redundan).
- **Brier Score** pada probabilitas biner target $p(y_t \mid x)$ terhadap $z \in \{0, 1\}$.
- **True Bonus Rate (TBR):** Proporsi pasangan Positif ($z=1$) yang lolos aturan bonus.
- **False Bonus Rate (`FBR-avg` & `FBR-worst`):**
  - Pada ID Negatif ($z=0$): proporsi yang lolos aturan bonus.
  - Pada Scribble / OOD:
    - **`FBR-avg`:** Rata-rata tingkat lolos bonus di seluruh 100 target kelas game.
    - **`FBR-worst`:** Proporsi sampel $x$ dengan $\max_{t \in \text{Game-100}} p(t \mid x) \ge 0.85$ (dan lolos OOD gate bila aktif) — mengukur skenario terburuk eksploitasi prompt tertentu.

### 4.3 Aturan Keputusan Bonus Eksplisit (*Decision Rule*)
- **Tanpa OOD Gate:** $\text{Bonus}(x, y_t) = \mathbb{I}[p(y_t \mid x) \ge 0.85]$
- **Dengan OOD Gate:** $\text{Bonus}(x, y_t) = \mathbb{I}[p(y_t \mid x) \ge 0.85 \;\wedge\; S_{\text{OOD}}(x) \ge \tau]$, di mana $\tau$ di-fit pada `val_calib` untuk mempertahankan **95% TPR pada ID valid (`TPR@95`)**.

---

## 5. Protokol Dataset, Arsitektur & Budget Komputasi

### 5.1 Dataset, Kebijakan `recognized`, dan Anti-Leakage
- **250 Kelas ID × 5.000 gambar (`recognized == true`):** Mencakup 100 kelas game + 150 kelas distraktor.
  - `train` (`4.000`/kelas) | `val_hpo` (`250`/kelas, khusus Optuna/early-stop) | `val_calib` (`250`/kelas, khusus fitting $T$, $T(c)$, dan $\tau$) | `test_clean` (`500`/kelas).
- **Limitasi & Test Campuran:** Ketergantungan pada flag `recognized == true` (yang berasal dari model Google) dicatat eksplisit sebagai limitasi seleksi; oleh karena itu evaluasi juga dilaporkan pada **`test_mixed`** (campuran natural `recognized == true` dan `false`).
- **95 Kelas Near-OOD (Stratifikasi Non-Circular):** Dibagi **sebelum training** berdasarkan kemiripan cosine embedding teks **CLIP / WordNet** terhadap 250 kelas ID menjadi **Near-OOD-Hard** (~30 kelas terdekat) dan **Near-OOD-Easy** (~65 kelas terjauh).
- **Disjoint Far-OOD (Train vs Test):**
  - *Train-OOD* (untuk OE & Reject Class): kurva Bezier acak + Gaussian/uniform noise.
  - *Test-OOD*: spiral/grid geometris, teks/angka acak, kanvas nyaris kosong/titik.
- **Protokol Data Manusia (Opsional/Tambahan):** Sampel gameplay nyata dikumpulkan secara acak (tanpa bias filter model produksi) dengan persetujuan ToS/tanpa PII, dilabeli oleh minimal 2 annotator independen (`Valid`, `Poor`, `Intentional Scribble`) dan dilaporkan *inter-annotator agreement* (**Cohen's $\kappa$**).

### 5.2 Kesetaraan Arsitektur `64×64` & Input 1-Channel
- Seluruh 4 model (`YOLOv8n-cls`, `MobileNetV3-Large`, `EfficientNet-B0`, `ResNet-18`) menerima input **1-channel grayscale `(1, 64, 64)`** dan dilatih *from scratch*.
- **Modifikasi Stem Seragam:** Agar feature map akhir tidak menyusut menjadi `2×2` (akibat downsampling default `32×`), stem awal keempat model disesuaikan secara seragam (`stride 2 → 1` pada conv pertama; dan menghilangkan `maxpool` awal pada `ResNet-18`) sehingga resolusi feature map sebelum global pooling tetap `4×4`–`8×8`.
- **Ablasi Pretrained:** `3-channel` hanya dipakai pada ablasi khusus `ImageNet-pretrained` vs `from-scratch` serta saat mengevaluasi `best_quickdraw_yolo.pt` produksi menggunakan **pipeline preprocessing aslinya** (`800×500 → 64×64 BGR`).

### 5.3 Budget Komputasi Realistis (`RTX 4060 Laptop 8GB`)
Untuk menghindari `60+` full run yang tidak realistis:
1. Jalankan **1-epoch timing benchmark** terlebih dahulu untuk mengunci jumlah epoch dan batch size.
2. **Optuna HPO** dijalankan **hanya pada Cross-Entropy (CE)** di subset representatif (`50 kelas × 1.000 gambar`, `val_hpo`), lalu *lr* dan *weight decay* terbaik dipakai ulang secara adil pada `Label Smoothing` dan `Focal Loss`.
3. **Faktorial `{CE, LS, Focal} × {No TS, TS}`** dijalankan di **4 arsitektur** (`3` seeds: `42, 123, 2026`).
4. **Baseline `Outlier Exposure` & `(K+1) Reject Class`** dijalankan pada **2 arsitektur terbaik** (hemat waktu sambil tetap memberi perbandingan yang adil).

### 5.4 Partial-Stroke, Distorsi & Uji Statistik
- **Partial-Stroke:** Dipotong berdasarkan **timestamp relatif** pada `.ndjson` (`25% / 50% / 75% / 100%` durasi), membandingkan **Global $T$** vs **Completeness-Aware $T(c)$**.
- **Distorsi:** *Horizontal flip* & *jitter* ringan diukur sebagai **invariansi**; *180° rotation* & *Ghost Ink* ekstrem diukur sebagai **graceful confidence degradation**.
- **Statistik & Latensi:** Melaporkan `mean ± std` (3 seeds) + **Paired Bootstrap 95% CI** (1.000 resamples pada sampel uji yang sama) untuk membandingkan antar metode, serta **p50 & p95 latency (ms)** untuk batch `1, 10, 20, 40` pada hardware & runtime eksplisit (`RTX 4060 Laptop 8GB` & `CPU`; `PyTorch FP32/FP16` & `ONNX`).

---

## 6. Referensi Pendukung Terverifikasi (*Related Work*)
1. **Eitz, M., Hays, J., & Alexa, M. (2012).** *How Do Humans Sketch Objects?* ACM TOG (SIGGRAPH 2012).
2. **Yu, Q., Yang, Y., Song, Y.-Z., Xiang, T., & Hospedales, T. M. (2015).** *Sketch-a-Net that Beats Humans.* BMVC 2015.
3. **Hendrycks, D., & Gimpel, K. (2017).** *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks.* ICLR 2017.
4. **Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).** *On Calibration of Modern Neural Networks.* ICML 2017.
5. **Ha, D., & Eck, D. (2018).** *A Neural Representation of Sketch Drawings.* ICLR 2018 (arXiv:1704.03477).
6. **Hendrycks, D., Mazeika, M., & Dietterich, T. G. (2019).** *Deep Anomaly Detection with Outlier Exposure.* ICLR 2019 (arXiv:1812.04606).
7. **Müller, R., Kornblith, S., & Hinton, G. E. (2019).** *When Does Label Smoothing Help?* NeurIPS 2019 (arXiv:1906.02629).
8. **Liu, W., Wang, X., Owens, J. D., & Li, Y. (2020).** *Energy-based Out-of-distribution Detection.* NeurIPS 2020.
