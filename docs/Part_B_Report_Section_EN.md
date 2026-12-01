# Part B: Kernel Function Comparison on 784-Dimensional Pixel Features

*(Prepared by Member B for integration into the CS5487 Course Project Report)*

---

## 1. Methodology: Linear vs. RBF Support Vector Machines

### 1.1 Soft-Margin Support Vector Machine Formulation
Given a binary training set $\{(\mathbf{x}_i, y_i)\}_{i=1}^{N}$ with feature vectors $\mathbf{x}_i \in \mathbb{R}^{784}$ and labels $y_i \in \{-1, +1\}$, a soft-margin Support Vector Machine (SVM) [1] finds a maximum-margin separating hyperplane $\mathbf{w}^\top \phi(\mathbf{x}) + b = 0$ in a feature space induced by mapping $\phi(\cdot)$ by solving:

$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{N} \xi_i \quad \text{subject to} \quad y_i\big(\mathbf{w}^\top \phi(\mathbf{x}_i) + b\big) \ge 1 - \xi_i,\;\; \xi_i \ge 0,\; \forall i,$$

where $C > 0$ is the regularization penalty trading off margin width ($2/\|\mathbf{w}\|_2$) against training margin violations $\xi_i$. Solving the Lagrangian dual expresses the decision function solely through inner products $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle$:

$$f(\mathbf{x}) = \sum_{i \in \mathcal{S}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b,$$

where $\mathcal{S} = \{i : \alpha_i > 0\}$ is the set of **support vectors** lying on or inside the margin.

### 1.2 Kernel Functions Compared
To isolate the effect of classifier nonlinearity while keeping the input representation fixed at the 784 normalized pixel intensities, we compare two kernels:

1. **Linear Kernel:**
   $$K_{\text{lin}}(\mathbf{x}, \mathbf{z}) = \mathbf{x}^\top \mathbf{z}.$$
   The feature map is the identity $\phi(\mathbf{x}) = \mathbf{x} \in \mathbb{R}^{784}$, yielding a single global hyperplane per binary subproblem. Only one hyperparameter ($C$) requires tuning.

2. **Radial Basis Function (RBF / Gaussian) Kernel:**
   $$K_{\text{rbf}}(\mathbf{x}, \mathbf{z}) = \exp\big(-\gamma \|\mathbf{x} - \mathbf{z}\|_2^2\big), \quad \gamma > 0.$$
   The RBF kernel implicitly maps $\mathbf{x}$ into an infinite-dimensional reproducing kernel Hilbert space, allowing smooth, curved, and multimodal class boundaries driven by local Euclidean similarity in pixel space. Two hyperparameters govern capacity: $C$ (margin violation penalty) and $\gamma$ (inverse squared kernel width). In the limit $\gamma \to 0^+$ with rescaled $C$, the RBF kernel approaches linear behavior, whereas excessively large $\gamma$ shrinks each support vector's influence radius and causes memorization of training instances.

### 1.3 Multi-Class Decomposition: One-vs-One (OvO) vs. One-vs-All (OvA)
Because standard SVMs are binary classifiers, 10-class digit recognition requires multi-class decomposition:
- **One-vs-One (OvO, native LIBSVM):** Trains $\binom{10}{2} = 45$ pairwise binary classifiers on balanced subsets ($400$ samples per pair per training trial) and predicts via majority voting. Each subproblem has fewer samples and cleaner geometry than separating one digit from nine heterogeneous digits combined.
- **One-vs-All (OvA / 1-vs-rest, PA-3 specification):** Trains $10$ binary classifiers, each separating one target digit ($+1$, $200$ samples) against the other nine digits ($-1$, $1,800$ samples), selecting the class with the largest signed margin distance $f_k(\mathbf{x})$. Because PA-3 explicitly discusses 1-vs-all while LIBSVM defaults to OvO, we evaluate OvO as our primary LIBSVM pipeline and include a full CV-tuned OvA ablation for completeness.

### 1.4 Advantages and Disadvantages
- **Linear SVM:** *Advantages:* Only one hyperparameter ($C$), fast training and inference, low overfitting risk in high dimensions, and directly interpretable pixel weights. *Disadvantages:* Cannot model curved or multimodal digit manifolds (e.g., slanted vs. upright strokes or different loop closures) in raw pixel space.
- **RBF-SVM:** *Advantages:* Captures nonlinear intra-class variations and curved inter-class boundaries without explicit feature engineering, achieving substantially higher accuracy on raw pixels. *Disadvantages:* Requires 2D $(C, \gamma)$ grid search, stores more support vectors (increasing memory and $O(|\mathcal{S}| d)$ prediction cost), and becomes sensitive to both curse-of-dimensionality distances and $\gamma$ misspecification—motivating Member C's PCA dimensionality-reduction study.

### 1.5 Third-Party Software Acknowledgment
All SVM models were trained using **LIBSVM** [3] as wrapped by `sklearn.svm.SVC` in **scikit-learn** v1.9.1 [4], with `OneVsRestClassifier` used for the supplementary OvA ablation.

---

## 2. Experimental Setup for Kernel Comparison

- **Dataset and Feature Scaling:** Experiments use the supplied `digits4000` subset [2] ($4,000$ grayscale $28 \times 28$ images, $400$ per digit class $0$–$9$). Each image is flattened to $\mathbf{x}_i \in \mathbb{R}^{784}$ and deterministically scaled to $[0, 1]$ via $\mathbf{x}_i / 255.0$ (measured scaling wall-clock time: $0.0044\text{ s}$ across all $4,000$ images).
- **Writer-Disjoint Two-Trial Split:** Both prescribed splits (`Trial 1` and `Trial 2`) are evaluated completely independently. Each split contains $2,000$ training and $2,000$ test images ($200$ per class) with zero writer overlap between train and test.
- **Strict Zero-Leakage Model Selection:** Within each trial's $2,000$-sample training set, hyperparameters are selected using 3-fold stratified cross-validation (`random_state=42`, $1,333$–$1,334$ training / $666$–$667$ validation samples per fold). Test sets remain strictly untouched until all hyperparameters are frozen.
- **Logarithmic Search Grids and Tie-Breaking:**
  - **Linear SVM (OvO):** $15$ values of $C \in \{10^{-4}, 3\times 10^{-4}, 10^{-3}, \dots, 300, 1000\}$.
  - **RBF-SVM (OvO):** $9 \times 9 = 81$ pairs of $C \in \{0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300\}$ and $\gamma \in \{10^{-4}, 3\times 10^{-4}, 10^{-3}, 3\times 10^{-3}, 0.01, 0.03, 0.1, 0.3, 1.0\}$.
  - **OvA Ablation:** $C \in \{10^{-3}, 0.01, 0.03, 0.1, 0.3, 1, 10, 100\}$ for Linear OvA, and $6 \times 5 = 30$ pairs ($C \in \{0.1, 1, 3, 10, 30, 100\}$, $\gamma \in \{10^{-3}, 3\times 10^{-3}, 0.01, 0.03, 0.1\}$) for RBF OvA.
  - **Deterministic Selection Rule:** Maximize mean 3-fold CV accuracy; break exact ties in favor of the smallest $C$ (strongest regularization) and then smallest $\gamma$ (smoothest kernel).
- **Evaluation and Timing Protocol:** After selecting optimal hyperparameters per trial, each model is refit on all $2,000$ training images and evaluated on the $2,000$ held-out test images. Cross-trial standard deviation uses sample std ($\text{ddof}=1$, matching PA-3's 1-NN reporting). Final training and prediction wall-clock times are averaged over $5$ single-threaded LIBSVM runs on an AMD64 16-core Windows 11 workstation (Python 3.14.3). Paired McNemar's exact two-sided binomial tests assess statistical significance between Linear and RBF predictions.

---

## 3. Experimental Results and Kernel Analysis

### 3.1 Overall Kernel Comparison
Table 1 summarizes test accuracy, selected hyperparameters, support vector counts, and computational costs across both trials alongside the course-supplied 1-NN Euclidean baseline.

| Model (784-d Pixels) | Trial 1 Acc | Trial 2 Acc | Mean ± Std | Best Params (T1 / T2) | Mean SVs (% Train) | Final Train Time (s) | Final Pred Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1-NN Baseline (Euclidean, PA-3) | 91.35% | 91.85% | 91.60% ± 0.35% | $k=1$ | — | — | — |
| Linear SVM (LIBSVM OvO) | 91.05% | 90.50% | 90.78% ± 0.39% | $C=0.03$ / $C=0.03$ | 1,008.0 (50.40%) | 0.1429 | 0.1789 |
| **RBF-SVM (LIBSVM OvO)** | **95.20%** | **94.75%** | **94.98% ± 0.32%** | $C=3,\gamma=0.03$ / $C=3,\gamma=0.03$ | 1,522.0 (76.10%) | 0.4421 | 0.8445 |
| Linear SVM (OvA Ablation) | 89.10% | 88.30% | 88.70% ± 0.57% | $C=0.03$ / $C=0.03$ | 2,235.5 (sum across 10) | 0.8519 | 0.3900 |
| RBF-SVM (OvA Ablation) | 95.70% | 95.15% | 95.43% ± 0.39% | $C=3,\gamma=0.03$ / $C=10,\gamma=0.03$ | 5,390.5 (sum across 10) | 1.8800 | 2.5629 |

*(Note: Two-decimal means `90.78%`, `94.98%`, and `95.43%` correspond to exact unrounded averages `90.775%`, `94.975%`, and `95.425%`.)*

**How much improvement does the nonlinear model bring?**
- **Linear SVM falls slightly behind 1-NN:** On raw 784-dimensional pixels, Linear SVM OvO achieves **90.78%** mean accuracy (**91.05%** in Trial 1, **90.50%** in Trial 2), trailing the local 1-NN baseline (**91.60%**) by **−0.83 percentage points (pp)** (`−0.825 pp`). Because handwritten digits exhibit nonlinear variations in stroke slant, thickness, and translation, a single global hyperplane per digit pair cannot separate curved class manifolds without sacrificing margin.
- **RBF-SVM delivers a decisive nonlinear gain:** Replacing the linear dot product with the RBF kernel elevates mean test accuracy to **94.98%** (**95.20%** in Trial 1, **94.75%** in Trial 2)—exceeding Linear SVM by **+4.20 pp** (+4.15 pp in Trial 1, +4.25 pp in Trial 2) and beating the 1-NN baseline by **+3.38 pp** (+3.85 pp in Trial 1, +2.90 pp in Trial 2). In terms of error reduction, the RBF kernel cuts mean classification error nearly in half from **9.23%** (`369/4,000` errors) to **5.03%** (`201/4,000` errors), a **45.53% relative error reduction** over Linear SVM and a **40.18% relative error reduction** over 1-NN.
- **Statistical Significance (McNemar's Test):** Across all $4,000$ pooled test evaluations, both classifiers are correct on $3,601$ samples and both fail on $171$ samples. On the $228$ discordant samples, RBF-SVM corrects **198** Linear SVM errors while introducing only **30** new errors (net gain **+168** samples; $\chi^2 = 122.32$, exact two-sided $p = 1.53 \times 10^{-31}$). The improvement is equally significant within each individual trial (Trial 1: $b=96, c=13, p=8.30 \times 10^{-17}$; Trial 2: $b=102, c=17, p=5.86 \times 10^{-16}$).

### 3.2 Hyperparameter Sensitivity Analysis
Figure 1 shows the 3-fold CV tuning behavior of Linear SVM across $C \in [10^{-4}, 1000]$:
- **Under-regularized vs. Over-regularized Regimes:** At very small $C$ ($10^{-4}$ to $10^{-3}$), the heavy margin-width penalty forces nearly every training sample to become a support vector ($100\%$ at $C \le 3\times 10^{-4}$), severely underfitting both training and validation folds (CV $\approx 57.5\%\text{–}61.6\%$ at $C=3\times 10^{-4}$).
- **Sharp Interior Peak and Saturation:** Validation accuracy peaks cleanly at **$C^* = 0.03$** in **both** trials (**90.95%** CV in Trial 1; **91.10%** CV in Trial 2), where training accuracy is $\approx 97.2\%$ and the support vector ratio drops to $\approx 57\%$. For $C \ge 0.3$, training accuracy saturates at $100.00\%$ while CV accuracy plateaus slightly lower ($\approx 90.35\%$) with $\approx 53\%$ support vectors—indicating that exact linear separation of the training folds slightly overfits writer-specific noise.

![Figure 1: Linear SVM CV Curve and Support Vector Ratio](../results/part_b/figures/fig1_linear_svm_cv_curve.png)

Figures 2 and 3 illustrate the 2D $(C, \gamma)$ landscape and 1D sensitivity slices for RBF-SVM:
- **Consistent Interior Optimum:** Both independent trials select **$C^* = 3$, $\gamma^* = 0.03$** strictly inside the search grid (**94.05%** CV in Trial 1; **94.20%** CV in Trial 2), confirming that the optimal bandwidth is robust across disjoint writer splits rather than an artifact of grid boundary selection.
- **Role of $\gamma$ (Figure 3a):** At small $\gamma$ ($10^{-4}$–$10^{-3}$), the Gaussian kernel becomes too broad and smooth, mimicking or underfitting the linear limit unless $C$ is raised substantially (for fixed $C^*=3$, CV drops to $75.9\%\text{–}78.6\%$ at $\gamma=10^{-4}$; even at $C=300$, small $\gamma \le 10^{-3}$ only recovers linear-level $\approx 90.5\%\text{–}91.4\%$ CV accuracy). Around $\gamma \in [0.01, 0.03]$, local RBF neighborhoods capture curved digit manifolds and exceed the Linear SVM ceiling by more than $+3\text{ pp}$ in CV. When $\gamma \ge 0.1$, training-fold accuracy reaches $100\%$ while validation accuracy collapses precipitously ($78.3\%\text{–}83.9\%$ at $\gamma=0.1$, $28.5\%\text{–}29.6\%$ at $\gamma=0.3$, and near-random $13.5\%\text{–}14.6\%$ at $\gamma=1.0$), because pairwise squared pixel distances $\|\mathbf{x}-\mathbf{z}\|_2^2$ cause $K(\mathbf{x},\mathbf{z}) \to 0$ for unseen writers, turning the model into a lookup table.
- **Role of $C$ (Figure 3b):** At $\gamma^* = 0.03$, CV accuracy climbs rapidly from $35.7\%\text{–}36.9\%$ ($C=0.03$) to $93.8\%\text{–}94.1\%$ ($C=1$) and peaks at $C=3$ ($94.05\%\text{–}94.20\%$), then remains remarkably stable ($94.04\%\text{–}94.20\%$) from $C=3$ to $C=300$, showing that once $\gamma$ defines appropriate local similarity, the RBF margin resists overfitting across high $C$.

![Figure 2: RBF-SVM 3-Fold CV Grid Search Heatmaps](../results/part_b/figures/fig2_rbf_svm_cv_heatmaps.png)

![Figure 3: RBF-SVM Parameter Sensitivity Slices](../results/part_b/figures/fig3_rbf_svm_param_slices.png)

### 3.3 Multi-Class Decomposition Insight (OvO vs. OvA)
Comparing LIBSVM's native OvO against PA-3's 1-vs-all (OvA) formulation reveals an illuminating interaction between kernel linearity and class imbalance:
- **Linear SVM prefers OvO (90.78% vs. 88.70%):** Separating one digit linearly from all nine remaining digits combined creates a highly non-convex, imbalanced ($1:9$) negative class, degrading Linear OvA by **−2.08 pp** relative to pairwise OvO.
- **RBF-SVM slightly benefits from OvA (95.43% vs. 94.98%):** Because the RBF kernel can wrap flexible, multi-modal boundaries around a single digit against a heterogeneous negative union—and every OvA classifier sees all $2,000$ samples to calibrate margin confidence globally—RBF OvA gains **+0.45 pp** over RBF OvO (Trial 1: **95.70%**, Trial 2: **95.15%**). However, this requires training $10$ full $2,000$-sample kernel problems instead of $45$ smaller $400$-sample problems, increasing final training time **$4.25\times$** ($0.442\text{ s} \to 1.880\text{ s}$) and prediction time **$3.03\times$** ($0.844\text{ s} \to 2.563\text{ s}$).

### 3.4 Model Complexity and Computational Cost (Bridge to PCA)
While RBF-SVM substantially boosts accuracy, it incurs a clear computational and memory penalty in 784 dimensions:
- **Support Vector Density:** Linear SVM requires an average of **1,008.0** unique support vectors (**50.40%** of the $2,000$-sample training set), whereas RBF-SVM retains **1,522.0** support vectors (**76.10%** of training data). In high-dimensional pixel space, flexible local boundaries recruit three-quarters of the training set as support vectors.
- **Training and Inference Latency:** Final fitting slows **$3.09\times$** ($0.1429\text{ s} \to 0.4421\text{ s}$), test prediction slows **$4.72\times$** ($0.1789\text{ s} \to 0.8445\text{ s}$), and single-core-equivalent 3-fold CV search increases **$7.13\times$** per trial ($100.39\text{ s} \to 715.86\text{ s}$ average across trials, though parallelized across 16 CPU cores it completes in $\approx 97\text{ s}$ wall-clock time). Because RBF kernel evaluations scale as $O(|\mathcal{S}| \cdot d)$ at test time, reducing dimension $d$ from $784$ via PCA (Member C's experiments) is directly motivated to compress both kernel evaluation cost and CV search overhead without sacrificing the nonlinear accuracy advantage.

### 3.5 Per-Class Accuracy, Confusion Patterns, and Error Analysis
Figures 4, 5, and 6 examine *where* the RBF kernel improves classification and *which* ambiguities persist:

![Figure 4: Overall and Per-Class Test Accuracy Comparison](../results/part_b/figures/fig4_kernel_comparison_per_class.png)

![Figure 5: Pooled Confusion Matrices Across Both Trials](../results/part_b/figures/fig5_confusion_matrices.png)

- **Class-by-Class Gains (Figure 4b):** Digits with simple, nearly canonical silhouettes (`1`: $98.00\% \to 98.25\%$, `+0.25 pp`; `0`: $96.50\% \to 97.50\%$, `+1.00 pp`; `4`: $94.50\% \to 95.00\%$, `+0.50 pp`) already achieve high accuracy under a linear boundary. Conversely, curved and topologically complex digits—which exhibit strong stroke-curvature and loop-closure diversity—show dramatic nonlinear gains: **digit `5`** jumps from **82.25% to 93.75% (+11.50 pp)**, **digit `8`** jumps from **82.25% to 93.75% (+11.50 pp)**, **digit `3`** improves from **87.50% to 92.75% (+5.25 pp)**, and **digit `2`** rises from **89.25% to 93.50% (+4.25 pp)**.
- **Confusion Matrix Breakdown (Figure 5):** Pooling all $4,000$ test predictions across both trials shows that RBF-SVM sharply suppresses the most frequent Linear SVM confusions:
  - `8 -> 1`: reduced from **19 to 1** (`-18` errors; narrow/compressed eights no longer collapse onto vertical strokes);
  - `5 -> 3` and `3 -> 5`: reduced from **23 to 9** (`-14`) and **16 to 7** (`-9`), respectively;
  - `8 -> 5`: reduced from **19 to 5** (`-14`);
  - `5 -> 6` and `6 -> 5`: reduced from **13 to 5** (`-8`) and **10 to 2** (`-8`).
- **Qualitative Disagreement & Hard Errors (Figure 6):** Row 1 displays representative Trial 1 test digits where Linear SVM fails but RBF-SVM predicts accurately (e.g., `#2069` narrow `0`, `#2220` slanted `1`, `#2606` thick `3`, `#3008` open-top `5`, `#3214` wide-loop `6`), demonstrating RBF's ability to match localized stroke prototypes even under slant or scale shifts. Row 2 shows remaining RBF failures, including both rare regressions where Linear succeeded (`#2431` cropped `2`, `#2635`/`#2719` `3` misread as `8`, `#2834` noisy `4` with an extra stray stroke) and shared hard errors where neither model succeeds (`#2046` pinched figure-eight-like `0`, `#2162` collapsed `0`, `#2191` broken-loop `0`, `#2209` thick bar-like `1`). These residual errors confirm that raw pixel Euclidean distances—even inside an RBF kernel—remain sensitive to extreme geometric distortion, broken loops, and background artifacts.

![Figure 6: Representative Trial 1 Disagreement and Failure Samples](../results/part_b/figures/fig6_disagreement_samples.png)

---

## 4. Member B Contribution Statement (for Final Report)

> **Member B (Kernel Function Comparison & Code Consolidation):** Implemented the standardized data-loading pipeline (`src/data_utils.py`) and the 784-dimensional SVM kernel comparison suite (`src/part_b_svm_kernels.py`), conducted 3-fold stratified cross-validation and writer-disjoint test evaluations for Linear SVM (OvO and OvA) and RBF-SVM (OvO and OvA), performed McNemar statistical significance testing and confusion/disagreement error analysis, generated Figures 1–6, authored the kernel comparison sections of the report, and consolidated the group's shared source-code repository.

## References
1. Cortes, C., & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
2. LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. *Proceedings of the IEEE*, 86(11), 2278–2324.
3. Chang, C.-C., & Lin, C.-J. (2011). LIBSVM: A library for support vector machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), 1–27.
4. Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
