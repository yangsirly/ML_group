# Part C: PCA Dimensionality Reduction and Efficiency Analysis with RBF-SVM

*(Prepared by Member C for integration into the CS5487 Course Project Report)*

---

## 1. Methodology: Principal Component Analysis (PCA) + RBF-SVM

### 1.1 PCA Formulation and Orthogonal Subspace Projection
Raw $28 \times 28$ handwritten digit images live in $\mathbb{R}^{784}$, yet many border pixels are identically zero across nearly all writers and neighboring stroke pixels are strongly correlated. Principal Component Analysis (PCA) [1] projects centered feature vectors onto an orthogonal $d$-dimensional subspace ($d \ll 784$) that preserves maximum data variance.

Given a training matrix $\mathbf{X}_{\text{tr}} \in \mathbb{R}^{N_{\text{tr}} \times 784}$ (computed strictly from the training split or training fold), we first compute the training mean $\boldsymbol{\mu} = \frac{1}{N_{\text{tr}}} \sum_{i=1}^{N_{\text{tr}}} \mathbf{x}_i$ and centered matrix $\tilde{\mathbf{X}}_{\text{tr}} = \mathbf{X}_{\text{tr}} - \mathbf{1}\boldsymbol{\mu}^\top$. Using exact Singular Value Decomposition (SVD),
$$\tilde{\mathbf{X}}_{\text{tr}} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top,$$
the top $d$ right singular vectors $\mathbf{W}_d = [\mathbf{v}_1, \dots, \mathbf{v}_d] \in \mathbb{R}^{784 \times d}$ span the principal subspace maximizing projected variance. Any training or unseen test sample $\mathbf{x} \in \mathbb{R}^{784}$ is then mapped to its compact representation:
$$\mathbf{z} = \mathbf{W}_d^\top (\mathbf{x} - \boldsymbol{\mu}) \in \mathbb{R}^{d}.$$

### 1.2 Interaction Between PCA and the RBF Kernel
Because the RBF kernel $K_{\text{rbf}}(\mathbf{z}_i, \mathbf{z}_j) = \exp(-\gamma \|\mathbf{z}_i - \mathbf{z}_j\|_2^2)$ depends solely on squared Euclidean distances, orthogonal projection has two important theoretical consequences:
1. **Distance Preservation & Denoising:** By Parseval's identity, $\|\mathbf{x}_i - \mathbf{x}_j\|_2^2 = \|\mathbf{z}_i - \mathbf{z}_j\|_2^2 + \|\mathbf{r}_i - \mathbf{r}_j\|_2^2$, where $\mathbf{r}_i$ is the residual in the discarded $(784 - d)$-dimensional tail. Because the leading principal components retain the vast majority of stroke-shape variance while the tail predominantly captures high-frequency writer jitter and pixel noise, discarding the tail acts as an unsupervised denoiser that can *improve* generalization while keeping the effective distance scale—and thus the optimal bandwidth $\gamma$—remarkably stable.
2. **Computational Compression:** At test time, evaluating an RBF-SVM requires $O(|\mathcal{S}| \cdot d)$ operations per test image (where $|\mathcal{S}|$ is the number of support vectors), plus a single matrix multiplication $O(784 \cdot d)$ for PCA projection. Reducing $d$ from $784$ to $60$ shrinks per-kernel-evaluation dimensionality by **$13.1\times$** and also reduces the number of support vectors needed to separate the cleaner subspace.

### 1.3 Advantages and Disadvantages of PCA + RBF-SVM
- **Advantages:** Substantially accelerates RBF-SVM training, 3-fold CV grid search, and test-time inference; reduces memory footprint (fewer support vectors of much lower dimension); removes high-frequency pixel noise, yielding slightly higher generalization accuracy and lower cross-trial variance than raw 784-dim pixels.
- **Disadvantages:** PCA is unsupervised (maximizes variance rather than class separability), so aggressive compression ($d \le 30$) can blur subtle discriminative strokes (e.g., loops distinguishing `3`, `4`, `6`); computing a full SVD on the training matrix incurs a one-time fitting cost ($0.51\text{–}0.77\text{ s}$ for $2,000 \times 784$) that only pays off when amortized across hyperparameter search or repeated inference.

### 1.4 Third-Party Software Acknowledgment
PCA projections were computed with `sklearn.decomposition.PCA(svd_solver="full")` and RBF-SVMs with **LIBSVM** [2] via `sklearn.svm.SVC` in **scikit-learn** v1.10.0 [3].

---

## 2. Experimental Setup for PCA Dimensionality Study

- **Shared Data & Zero-Leakage Protocol:** Using the shared loader `src/data_utils.py`, all $4,000$ images from `digits4000` are deterministically scaled to $[0, 1]$ (`X / 255.0`). Both writer-disjoint splits (`Trial 1` and `Trial 2`, $2,000$ train / $2,000$ test each) are evaluated independently.
- **Candidate Dimensions & Reference:** We evaluate $d \in \{30, 60, 100, 150\}$ and compare directly against Member B's unreduced $784$-dimensional RBF-SVM reference (`results/part_b/rbf_784_reference_for_C.json`).
- **Strict In-Fold PCA Fitting:** Inside each trial's 3-fold stratified cross-validation (`random_state=42`, identical splits to Member B), PCA is fitted **exclusively on the training fold** ($1,333\text{–}1,334$ images) before projecting the training and validation folds. Neither validation nor test images ever influence $\boldsymbol{\mu}$ or $\mathbf{W}_d$.
- **Hyperparameter Grid & Joint Dimension Selection:** For every $(trial, d)$, we search the exact same $9 \times 9 = 81$ logarithmic grid as Member B: $C \in \{0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300\}$ and $\gamma \in \{10^{-4}, 3\times 10^{-4}, \dots, 1.0\}$, maximizing mean 3-fold CV accuracy with deterministic tie-breaking (smallest $C$, then smallest $\gamma$). To select the single best PCA dimension per trial without test leakage, we pick the dimension with the highest mean 3-fold CV accuracy (breaking ties toward smaller $d$).
- **Same-Hardware Timing & Statistical Testing:** Final PCA fit, train/test transform, SVM fit, and SVM predict wall-clock times are averaged over $5$ single-threaded runs on an AMD64 20-thread Windows 11 machine (Python 3.12.13). For an apples-to-apples speed comparison, we also re-timed Member B's exact $784$-dim optimum ($C=3, \gamma=0.03$) for $5$ repeats on the same machine, verifying bit-for-bit identical test accuracies (**95.20%** / **94.75%**) and support vector counts (**1,532** / **1,512**). Paired exact two-sided McNemar's tests compare each PCA dimension against the $784$-dim RBF-SVM across all $4,000$ pooled test predictions.

---

## 3. Experimental Results and Efficiency Analysis

### 3.1 Variance Spectrum and Qualitative Reconstruction
Figure 1 illustrates how rapidly variance concentrates in the leading principal components across both training splits (which overlap almost identically):
- **$d = 30$** captures **73.90%** of total pixel variance (Trial 1: 73.50%, Trial 2: 74.30%)—reconstructed digits preserve global silhouettes (`0`, `3`, `8`, `9`) but lose crisp edge sharpness.
- **$d = 60$** captures **86.05%** of variance (85.80% / 86.31%)—stroke thickness, curvature, and loop closures are clearly reconstructed while background speckle is suppressed.
- **$d = 100$** crosses the 90% mark at **92.14%** (91.99% / 92.29%).
- **$d = 150$** exceeds 95% at **95.44%** (95.37% / 95.51%), visually almost indistinguishable from the raw $784$-dim originals.

![Figure 1: PCA Explained Variance Spectrum and Qualitative Digit Reconstructions](../results/part_c/figures/fig1_pca_explained_variance.png)

### 3.2 Dimension vs. Accuracy, Support Vectors, and Runtime (with 784-Dim Reference)
Table 1 and Figure 2 present the complete performance and timing comparison across $d \in \{30, 60, 100, 150\}$ alongside the unreduced $784$-dim RBF-SVM reference.

| Feature Dim ($d$) | Variance Retained | Best $(C, \gamma)$ (T1 / T2) | Mean 3-Fold CV Acc | Trial 1 Test Acc | Trial 2 Test Acc | Mean ± Std (`ddof=1`) | $\Delta$ vs. 784 (pp) | Mean SVs (% Train) | PCA Fit+Tr / Te (s) | SVM Train / Pred (s) | Total Pred Speedup | 3-Fold CV Single-Core (s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **30** | 73.90% | $(3,0.03)$ / $(3,0.03)$ | 94.40% | 95.10% | 95.00% | 95.05% ± 0.07% | +0.08 | 1,101.5 (55.1%) | 0.510 / 0.0024 | 0.058 / 0.139 | **5.39×** | **66.4 s** |
| **60 ★** | **86.05%** | **$(3,0.03)$ / $(3,0.03)$** | **94.60%** | **95.35%** | **95.25%** | **95.30% ± 0.07%** | **+0.33** | **1,308.0 (65.4%)** | **0.618 / 0.0027** | **0.090 / 0.168** | **4.44×** | **77.6 s** |
| **100** | 92.14% | $(10,0.03)$ / $(3,0.03)$ | 94.45% | 95.35% | 95.25% | 95.30% ± 0.07% | +0.33 | 1,406.0 (70.3%) | 0.602 / 0.0033 | 0.115 / 0.199 | 3.76× | 92.5 s |
| **150** | 95.44% | $(3,0.03)$ / $(3,0.03)$ | 94.22% | 95.40% | 95.15% | 95.28% ± 0.18% | +0.30 | 1,458.0 (72.9%) | 0.765 / 0.0038 | 0.142 / 0.227 | 3.29× | 123.1 s |
| **784 (Ref)** | 100.00% | $(3,0.03)$ / $(3,0.03)$ | 94.12% | 95.20% | 94.75% | 94.98% ± 0.32% | 0.00 | 1,522.0 (76.1%) | 0.000 / 0.0000 | 0.523 / 0.760 | 1.00× | 715.9 s *(B ref)* |

*(Note: ★ marks the CV-selected optimum in both Trial 1 and Trial 2. Same-hardware timings are 5-run averages on Member C's workstation; 784-dim single-core CV search time is Member B's reference from `rbf_784_reference_for_C.json`.)*

![Figure 2: PCA + RBF-SVM Accuracy, Runtime Breakdown, and Speedup vs. 784-Dim Reference](../results/part_c/figures/fig2_dim_vs_accuracy_and_time.png)

Key quantitative findings:
1. **PCA Improves—Rather Than Sacrifices—Accuracy:** Every tested PCA dimension ($30, 60, 100, 150$) equals or surpasses the unreduced $784$-dim RBF-SVM (**94.98%**). Accuracy rises sharply from $d=30$ (**95.05%**) to a plateau at $d=60$ (**95.30%**) and $d=100$ (**95.30%**), before dipping slightly at $d=150$ (**95.28%**) and $d=784$ (**94.98%**). At $d=60$, PCA + RBF-SVM beats the $784$-dim RBF-SVM by **+0.33 pp** (cutting pooled errors from $201$ to $188$), beats the 1-NN baseline (**91.60%**) by **+3.70 pp**, and beats Linear SVM (**90.78%**) by **+4.53 pp**. Moreover, cross-trial standard deviation drops by **$4.5\times$** (from **0.32%** at $784$ dims to **0.07%** at $d=60$), showing that removing noisy trailing pixel components stabilizes generalization across unseen writers.
2. **Paired McNemar's Significance vs. 784-Dim:** Pooling all $4,000$ test samples, $d=60$ corrects **28** errors made by the $784$-dim RBF-SVM while introducing only **15** new errors (net **+13**, exact $p = 0.0660$; Trial 2 alone is significant at $p = 0.0414$). Both $d=100$ ($21$ vs. $8$, net **+13**, $p = 0.0241$) and $d=150$ ($15$ vs. $3$, net **+12**, $p = 0.0075$) reach $p < 0.05$, confirming that removing low-variance pixel dimensions delivers a statistically real denoising benefit.
3. **Hyperparameter Stability Across Dimensions (Figure 3):** Remarkably, $\gamma^* = 0.03$ is selected across *every* dimension and *every* trial, and $C^* = 3$ is selected in $7$ out of $8$ `(trial, dim)` runs (only Trial 1 at $d=100$ selects $C=10$, differing by less than $0.05\text{ pp}$ in CV from $C=3$). Because PCA preserves ~74%–95% of pairwise squared distances in an orthogonal basis without rescaling, the effective RBF distance scale remains nearly invariant. Notably, at lower dimensions ($d=30, 60$), the high-$\gamma$ overfitting cliff ($\gamma = 0.1$) is much gentler (CV remains **91.1%–93.7%** at $\gamma=0.1$ vs. **78.3%–83.9%** in $784$ dims), because fewer noisy dimensions inflate pairwise distances.

![Figure 3: PCA + RBF-SVM 3-Fold CV Grid Search Heatmaps Across Dimensions](../results/part_c/figures/fig3_pca_cv_heatmaps.png)

### 3.3 Computational Efficiency and Amortization Analysis
Disaggregating feature extraction, SVM fitting, inference, and CV search (Figures 2b, 2c, and 4) reveals a crucial practical insight:
- **Inference Latency (4.44×–5.39× Faster):** Projecting $2,000$ test images through $\mathbf{W}_d$ takes only **$0.0024\text{–}0.0038\text{ s}$** (~1.3–1.9 microseconds per image)—less than **2%** of total test time. Combined with smaller $d$ and fewer support vectors (**1,308** at $d=60$ vs. **1,522** at $784$, a **14.1% SV reduction** and **$15.2\times$ reduction in SV memory** $1,308 \times 60$ vs. $1,522 \times 784$), total end-to-end prediction time drops from **$0.760\text{ s}$** to **$0.171\text{ s}$** at $d=60$ (**4.44× speedup**) and **$0.141\text{ s}$** at $d=30$ (**5.39× speedup**).
- **SVM Fitting vs. One-Time PCA Fit Cost:** Pure LIBSVM training speeds up **$5.81\times$** at $d=60$ ($0.523\text{ s} \to 0.090\text{ s}$) and **$8.98\times$** at $d=30$ ($0.058\text{ s}$). However, computing an exact `full` SVD on a $2,000 \times 784$ matrix costs **$0.51\text{–}0.77\text{ s}$**. Consequently, for a *single* model fit with known hyperparameters, total train-pipeline time ($0.57\text{–}0.91\text{ s}$) is comparable to or slightly higher than raw $784$-dim SVM training ($0.523\text{ s}$).
- **Massive CV Search Amortization (~9.2× Faster at $d=60$):** In realistic model development—where $81$ hyperparameter combinations are evaluated across $3$ folds—PCA is fitted only **once per fold** ($3$ SVD calls total, ~1–2 seconds) and reused across all $81$ SVM fits. Single-core-equivalent CV search time plummets from **715.9 s** ($784$-dim) to **77.6 s** ($d=60$, **$9.2\times$ reduction**) and **66.4 s** ($d=30$, **$10.8\times$ reduction**).

![Figure 4: Accuracy–Inference Latency Pareto Frontier and CV Search Cost](../results/part_c/figures/fig4_efficiency_pareto_and_speedup.png)

### 3.4 Per-Class Gains and Which Dimension Is Most Worth Adopting?
Figure 5 compares pooled per-class accuracy between our recommended $d=60$ model and the $784$-dim RBF-SVM. PCA $d=60$ improves $7$ of the $10$ digit classes, with the largest gains on **`2` (+1.25 pp, 93.50% $\to$ 94.75%)**, **`9` (+1.25 pp, 93.00% $\to$ 94.25%)**, and **`3` (+0.50 pp, 92.75% $\to$ 93.25%)**, while experiencing only tiny **−0.25 pp** (1-sample out of 400) dips on `5`, `6`, and `8`.

![Figure 5: Per-Class Accuracy Comparison (PCA d=60 vs. 784-Dim RBF-SVM)](../results/part_c/figures/fig5_per_class_and_mcnemar.png)

**Recommendation: PCA $d = 60$ is the optimal operating point.**
1. **Strict Zero-Leakage Selection:** Both Trial 1 (**94.45% CV**) and Trial 2 (**94.75% CV**) independently select $d = 60$ via 3-fold CV—the highest CV accuracy among all tested dimensions including $784$ (**94.12%**).
2. **Pareto-Optimal Accuracy & Stability:** $d = 60$ achieves the joint-highest test accuracy (**95.30% ± 0.07%**, tied with $d=100$ and exceeding $d=30$, $d=150$, and $d=784$), while cutting cross-trial variance by $4.5\times$.
3. **Strongest Overall Efficiency:** Compared with $784$-dim RBF-SVM, $d=60$ delivers a **$4.44\times$ end-to-end prediction speedup**, **$5.81\times$ SVM training speedup**, **~$9.2\times$ CV search speedup**, and **$15.2\times$ support-vector storage compression** ($92.3\%$ feature compression). Increasing to $d=100$ or $d=150$ adds $18\%\text{–}35\%$ more inference latency and $19\%\text{–}59\%$ more CV search cost for zero additional mean accuracy, whereas shrinking to $d=30$ forfeits $0.25\text{ pp}$ accuracy (notably hurting `3`, `4`, and `6` by $0.75\text{–}1.00\text{ pp}$) for only a marginal $0.030\text{ s}$ inference saving.

---

## References
1. Jolliffe, I. T. (2002). *Principal Component Analysis* (2nd ed.). Springer.
2. Chang, C.-C., & Lin, C.-J. (2011). LIBSVM: A library for support vector machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), 1–27.
3. Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
