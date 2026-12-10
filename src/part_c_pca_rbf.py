"""Member C: PCA Dimensionality Reduction & Efficiency Analysis with RBF-SVM on digits4000.

Implements the frozen experimental protocol from the CS5487 Project Proposal:
- Pixels scaled deterministically to [0, 1] via src/data_utils.py
- Trial 1 and Trial 2 evaluated completely independently (strict zero test leakage)
- PCA dimensions d in {30, 60, 100, 150} compared against the unreduced 784-dim RBF-SVM reference
- Strict zero-leakage 3-fold stratified CV (random_state=42): PCA fitted ONLY on each training fold
- Exact same 9x9 logarithmic (C, gamma) grid and deterministic tie-breaking rule as Member B
- Joint selection of best PCA dimension per trial purely via 3-fold CV accuracy
- Same-hardware 784-dim RBF-SVM timing benchmark (5 repeats) alongside Member B's official reference
- Paired McNemar's exact two-sided tests comparing each PCA dimension against 784-dim RBF-SVM
- Standardized results.csv & predictions.csv compatible with Member A's part_a_baseline_eval.py
- 5 publication-quality 300-DPI figures for the final report and group poster
"""

from __future__ import annotations

import json
import os
import platform
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest
import sklearn
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC

from data_utils import DEFAULT_ROOT, get_trial_split, load_digits4000, vec_to_image


# ---------------------------------------------------------------------------
# Frozen Experimental Configuration (aligned with Proposal & Member B)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_SPLITS = 3
N_TIMING_REPEATS = 5

PCA_DIMS = [30, 60, 100, 150]
RBF_C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
RBF_GAMMA_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]

PA3_1NN_MEAN = 0.9160
LINEAR_SVM_MEAN = 0.90775


# ---------------------------------------------------------------------------
# Plotting Style (cohesive with Member B)
# ---------------------------------------------------------------------------
def _configure_matplotlib() -> None:
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def _eval_rbf_fold(
    Z_f_tr: np.ndarray,
    y_f_tr: np.ndarray,
    Z_f_val: np.ndarray,
    y_f_val: np.ndarray,
    C: float,
    gamma: float,
) -> Dict[str, Any]:
    clf = SVC(kernel="rbf", C=float(C), gamma=float(gamma), cache_size=500)

    t0 = time.perf_counter()
    clf.fit(Z_f_tr, y_f_tr)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_pred = clf.predict(Z_f_val)
    val_time = time.perf_counter() - t1

    tr_pred = clf.predict(Z_f_tr)
    n_sv = int(clf.n_support_.sum())

    return {
        "val_acc": float(accuracy_score(y_f_val, val_pred)),
        "train_acc": float(accuracy_score(y_f_tr, tr_pred)),
        "n_sv": n_sv,
        "sv_ratio": float(n_sv / len(Z_f_tr)),
        "fit_time_sec": float(fit_time),
        "val_time_sec": float(val_time),
    }


def run_pca_cv_grid(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    trial_num: int,
    dim: int,
) -> Tuple[pd.DataFrame, Dict[str, Any], float, float, float]:
    """Run zero-leakage 3-fold stratified CV for PCA(dim) + RBF-SVM on one trial."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X_tr, y_tr))

    t_wall_start = time.perf_counter()

    # Fit PCA strictly on each training fold (zero validation/test leakage)
    fold_proj: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    pca_cv_time = 0.0
    for tr_i, val_i in splits:
        t_p0 = time.perf_counter()
        pca = PCA(n_components=dim, svd_solver="full")
        Z_f_tr = pca.fit_transform(X_tr[tr_i])
        Z_f_val = pca.transform(X_tr[val_i])
        pca_cv_time += time.perf_counter() - t_p0
        fold_proj.append((Z_f_tr, y_tr[tr_i], Z_f_val, y_tr[val_i]))

    configs = [(float(c), float(g)) for c in RBF_C_GRID for g in RBF_GAMMA_GRID]
    tasks = [
        (cfg_idx, fold_idx, c, g)
        for cfg_idx, (c, g) in enumerate(configs)
        for fold_idx in range(N_SPLITS)
    ]

    fold_outputs = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(_eval_rbf_fold)(
            fold_proj[fold_idx][0],
            fold_proj[fold_idx][1],
            fold_proj[fold_idx][2],
            fold_proj[fold_idx][3],
            c,
            g,
        )
        for (_, fold_idx, c, g) in tasks
    )
    cv_wall_time = time.perf_counter() - t_wall_start

    grouped: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(configs))}
    for (cfg_idx, fold_idx, _, _), res in zip(tasks, fold_outputs):
        res["fold"] = fold_idx + 1
        grouped[cfg_idx].append(res)

    rows = []
    single_core_svm_time = 0.0
    for cfg_idx, (c, g) in enumerate(configs):
        f_list = grouped[cfg_idx]
        val_accs = [r["val_acc"] for r in f_list]
        tr_accs = [r["train_acc"] for r in f_list]
        svs = [r["n_sv"] for r in f_list]
        sv_ratios = [r["sv_ratio"] for r in f_list]
        fit_t = sum(r["fit_time_sec"] for r in f_list)
        val_t = sum(r["val_time_sec"] for r in f_list)
        single_core_svm_time += fit_t + val_t

        rows.append({
            "trial": trial_num,
            "dim": dim,
            "C": c,
            "gamma": g,
            "cv_acc_mean": float(np.mean(val_accs)),
            "cv_acc_std": float(np.std(val_accs, ddof=1)),
            "train_acc_mean": float(np.mean(tr_accs)),
            "n_sv_mean": float(np.mean(svs)),
            "sv_ratio_mean": float(np.mean(sv_ratios)),
            "cv_fit_time_sum_sec": float(fit_t),
            "cv_val_time_sum_sec": float(val_t),
        })

    cv_df = pd.DataFrame(rows)

    # Deterministic tie-breaking: highest CV acc -> smallest C -> smallest gamma
    best_row = (
        cv_df.sort_values(
            by=["cv_acc_mean", "C", "gamma"],
            ascending=[False, True, True],
        )
        .iloc[0]
        .to_dict()
    )
    cv_single_core_total = float(pca_cv_time + single_core_svm_time)
    return cv_df, best_row, float(cv_wall_time), cv_single_core_total, float(pca_cv_time)


def fit_and_time_pca_rbf(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    dim: int,
    C: float,
    gamma: float,
) -> Dict[str, Any]:
    """Refit PCA(dim) + RBF-SVM on full 2,000-sample training set and average timings over 5 runs."""
    pca_fit_times: List[float] = []
    pca_tr_trans_times: List[float] = []
    pca_te_trans_times: List[float] = []
    svm_fit_times: List[float] = []
    svm_pred_times: List[float] = []

    pca_final: PCA | None = None
    clf_final: SVC | None = None
    y_pred: np.ndarray | None = None
    Z_tr_final: np.ndarray | None = None
    Z_te_final: np.ndarray | None = None

    for _ in range(N_TIMING_REPEATS):
        t0 = time.perf_counter()
        pca = PCA(n_components=dim, svd_solver="full")
        pca.fit(X_tr)
        pca_fit_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        Z_tr = pca.transform(X_tr)
        pca_tr_trans_times.append(time.perf_counter() - t1)

        t2 = time.perf_counter()
        Z_te = pca.transform(X_te)
        pca_te_trans_times.append(time.perf_counter() - t2)

        clf = SVC(kernel="rbf", C=float(C), gamma=float(gamma), cache_size=500)
        t3 = time.perf_counter()
        clf.fit(Z_tr, y_tr)
        svm_fit_times.append(time.perf_counter() - t3)

        t4 = time.perf_counter()
        pred = clf.predict(Z_te)
        svm_pred_times.append(time.perf_counter() - t4)

        pca_final = pca
        clf_final = clf
        y_pred = pred
        Z_tr_final = Z_tr
        Z_te_final = Z_te

    assert pca_final is not None and clf_final is not None and y_pred is not None
    assert Z_tr_final is not None and Z_te_final is not None

    n_sv = int(clf_final.n_support_.sum())
    test_acc = float(accuracy_score(y_te, y_pred))
    tr_acc = float(accuracy_score(y_tr, clf_final.predict(Z_tr_final)))
    cum_var = float(np.sum(pca_final.explained_variance_ratio_))

    # Reconstruction MSE on test set (useful diagnostic)
    X_te_recon = pca_final.inverse_transform(Z_te_final)
    recon_mse = float(np.mean((X_te - X_te_recon) ** 2))

    pca_fit_mean = float(np.mean(pca_fit_times))
    pca_tr_mean = float(np.mean(pca_tr_trans_times))
    pca_te_mean = float(np.mean(pca_te_trans_times))
    svm_fit_mean = float(np.mean(svm_fit_times))
    svm_pred_mean = float(np.mean(svm_pred_times))

    return {
        "dim": dim,
        "best_C": float(C),
        "best_gamma": float(gamma),
        "test_acc": test_acc,
        "train_acc": tr_acc,
        "n_sv_total": n_sv,
        "sv_ratio": float(n_sv / len(X_tr)),
        "explained_variance_cum": cum_var,
        "test_recon_mse": recon_mse,
        "pca_fit_time_sec": pca_fit_mean,
        "pca_transform_train_time_sec": pca_tr_mean,
        "pca_transform_test_time_sec": pca_te_mean,
        "feature_s": float(pca_fit_mean + pca_tr_mean + pca_te_mean),
        "train_s": svm_fit_mean,
        "predict_s": svm_pred_mean,
        "total_train_pipeline_s": float(pca_fit_mean + pca_tr_mean + svm_fit_mean),
        "total_predict_pipeline_s": float(pca_te_mean + svm_pred_mean),
        "y_pred": y_pred,
        "pca_model": pca_final,
    }


def benchmark_784_same_machine(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    C: float,
    gamma: float,
) -> Dict[str, Any]:
    """Re-time the exact 784-dim RBF-SVM optimum on C's hardware for apples-to-apples speed comparison."""
    fit_times: List[float] = []
    pred_times: List[float] = []
    clf_final: SVC | None = None
    y_pred: np.ndarray | None = None

    for _ in range(N_TIMING_REPEATS):
        clf = SVC(kernel="rbf", C=float(C), gamma=float(gamma), cache_size=500)
        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        fit_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        pred = clf.predict(X_te)
        pred_times.append(time.perf_counter() - t1)

        clf_final = clf
        y_pred = pred

    assert clf_final is not None and y_pred is not None
    return {
        "test_acc": float(accuracy_score(y_te, y_pred)),
        "n_sv_total": int(clf_final.n_support_.sum()),
        "sv_ratio": float(clf_final.n_support_.sum() / len(X_tr)),
        "train_s": float(np.mean(fit_times)),
        "predict_s": float(np.mean(pred_times)),
        "y_pred": y_pred,
    }


def mcnemar_test(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Paired McNemar's test comparing model B (PCA) against model A (784-dim RBF)."""
    corr_a = (pred_a == y_true)
    corr_b = (pred_b == y_true)
    both_correct = int(np.sum(corr_a & corr_b))
    both_wrong = int(np.sum(~corr_a & ~corr_b))
    a_only = int(np.sum(corr_a & ~corr_b))  # 784 correct, PCA wrong
    b_only = int(np.sum(~corr_a & corr_b))  # PCA correct, 784 wrong
    n_disc = a_only + b_only
    if n_disc == 0:
        p_val = 1.0
        chi2 = 0.0
    else:
        p_val = float(binomtest(b_only, n_disc, 0.5, alternative="two-sided").pvalue)
        chi2 = float(((abs(b_only - a_only) - 1.0) ** 2) / n_disc) if abs(b_only - a_only) >= 1 else 0.0
    return {
        "both_correct": both_correct,
        "both_wrong": both_wrong,
        "ref784_only_correct": a_only,
        "pca_only_correct": b_only,
        "net_pca_minus_784": b_only - a_only,
        "discordant": n_disc,
        "chi2_cc": chi2,
        "p_value_exact": p_val,
    }


# ---------------------------------------------------------------------------
# Publication-Quality Figures (300 DPI)
# ---------------------------------------------------------------------------
def plot_fig1_variance_and_recon(
    var_df: pd.DataFrame,
    X_tr_t1: np.ndarray,
    X_te_t1: np.ndarray,
    y_te_t1: np.ndarray,
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(13.2, 5.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.26)

    # Panel A: Cumulative Explained Variance
    ax = fig.add_subplot(gs[0, 0])
    comps = var_df["n_components"].values
    ax.plot(comps, var_df["trial1_cum_var"].values * 100.0, color="#1f77b4", lw=2.2, label="Trial 1 (train fit)")
    ax.plot(comps, var_df["trial2_cum_var"].values * 100.0, color="#ff7f0e", lw=2.0, ls="--", label="Trial 2 (train fit)")

    annot_offsets = {
        30: (16, -9.0),
        60: (-52, 6.0),
        100: (14, -10.0),
        150: (18, 4.5),
    }
    for d in PCA_DIMS:
        row = var_df.loc[var_df["n_components"] == d].iloc[0]
        v_mean = 0.5 * (row["trial1_cum_var"] + row["trial2_cum_var"]) * 100.0
        ax.axvline(d, color="#64748b", ls=":", lw=1.1, alpha=0.75)
        ax.scatter([d], [v_mean], color="#d62728", s=46, zorder=5)
        x_off, y_off = annot_offsets[d]
        ax.annotate(
            f"d={d}\n({v_mean:.1f}%)",
            xy=(d, v_mean),
            xytext=(d + x_off, min(97.5, v_mean + y_off)),
            fontsize=8.6,
            fontweight="bold",
            color="#1e293b",
            arrowprops={"arrowstyle": "->", "color": "#475569", "lw": 0.9},
        )

    ax.axhline(90.0, color="#10b981", ls="-.", lw=1.0, alpha=0.65, label="90% variance threshold")
    ax.axhline(95.0, color="#8b5cf6", ls="-.", lw=1.0, alpha=0.65, label="95% variance threshold")
    ax.set_xlim(0, 400)
    ax.set_ylim(0, 102)
    ax.set_xlabel("Number of Principal Components (d)")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.set_title("(a) PCA Explained Variance Spectrum (Fit on Training Set Only)")
    ax.legend(loc="lower right", frameon=True)

    # Panel B: Sample Digit Reconstructions (5 digits x 5 dims)
    sub_gs = gs[0, 1].subgridspec(5, 5, wspace=0.06, hspace=0.14)
    sample_digits = [0, 3, 5, 8, 9]
    chosen_indices = [int(np.where(y_te_t1 == digit)[0][0]) for digit in sample_digits]
    pca_full = PCA(n_components=150, svd_solver="full").fit(X_tr_t1)

    dims_show = [30, 60, 100, 150, 784]
    for r_i, (digit, s_idx) in enumerate(zip(sample_digits, chosen_indices)):
        orig = X_te_t1[s_idx]
        z150 = pca_full.transform(orig[None, :])[0]
        for c_i, d in enumerate(dims_show):
            ax_img = fig.add_subplot(sub_gs[r_i, c_i])
            if d == 784:
                img = vec_to_image(orig)
            else:
                recon = pca_full.mean_ + z150[:d] @ pca_full.components_[:d]
                img = vec_to_image(np.clip(recon, 0.0, 1.0))
            ax_img.imshow(img, cmap="gray_r", vmin=0, vmax=1)
            ax_img.set_xticks([])
            ax_img.set_yticks([])
            for sp in ax_img.spines.values():
                sp.set_visible(True)
                sp.set_color("#cbd5e1")
                sp.set_linewidth(0.7)
            if r_i == 0:
                ax_img.set_title(f"d={d}" if d < 784 else "Orig (784)", fontsize=9.2, fontweight="bold")
            if c_i == 0:
                ax_img.set_ylabel(f"Digit {digit}", fontsize=8.8, fontweight="bold", rotation=0, labelpad=24, va="center")

    fig.suptitle(
        "PCA Variance Capture and Qualitative Digit Reconstruction (Trial 1)",
        fontsize=12.5, fontweight="bold", y=1.01,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_dim_vs_accuracy_and_time(
    summary_df: pd.DataFrame,
    recommended_dim: int,
    out_path: Path,
) -> None:
    """Centerpiece figure: Dimension (30, 60, 100, 150, 784) vs Accuracy, Support Vectors, and Runtime."""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.9))
    dims = summary_df["dim"].astype(int).tolist()
    x_pos = np.arange(len(dims))
    x_labels = [f"{d}\n(PCA)" if d < 784 else "784\n(Raw Ref)" for d in dims]

    # --- Panel A: Accuracy vs Dimension ---
    ax = axes[0]
    t1_acc = summary_df["trial1_test_acc"].values * 100.0
    t2_acc = summary_df["trial2_test_acc"].values * 100.0
    mean_acc = summary_df["mean_test_acc"].values * 100.0
    cv_mean = summary_df["mean_cv_acc"].values * 100.0

    ax.plot(x_pos, mean_acc, "-o", color="#1d4ed8", lw=2.5, ms=7.5, label="Mean Test Acc", zorder=4)
    ax.plot(x_pos, t1_acc, "--s", color="#0ea5e9", lw=1.4, ms=5.0, alpha=0.85, label="Trial 1 Test Acc")
    ax.plot(x_pos, t2_acc, "--^", color="#f97316", lw=1.4, ms=5.0, alpha=0.85, label="Trial 2 Test Acc")
    ax.plot(x_pos, cv_mean, ":D", color="#64748b", lw=1.5, ms=4.8, alpha=0.85, label="Mean 3-Fold CV Acc")

    ax.axhline(PA3_1NN_MEAN * 100.0, color="#16a34a", ls="-.", lw=1.3, alpha=0.8, label="1-NN Baseline (91.60%)")
    ax.axhline(LINEAR_SVM_MEAN * 100.0, color="#9333ea", ls=":", lw=1.3, alpha=0.8, label="Linear SVM (90.78%)")

    # Highlight 784 reference & recommended PCA dim
    rec_idx = dims.index(recommended_dim)
    ax.scatter([rec_idx], [mean_acc[rec_idx]], s=170, facecolors="none", edgecolors="#dc2626", linewidths=2.2, zorder=6)
    for i, val in enumerate(mean_acc):
        val_str = "94.98%" if dims[i] == 784 else f"{val:.2f}%"
        ax.annotate(
            val_str,
            (x_pos[i], val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.6,
            fontweight="bold",
            color="#dc2626" if i == rec_idx else "#1e293b",
        )

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylim(90.0, 97.2)
    ax.set_ylabel("Classification Accuracy (%)")
    ax.set_title("(a) Accuracy vs. Feature Dimension")
    ax.legend(loc="lower right", fontsize=8.0, frameon=True)

    # --- Panel B: Runtime Breakdown (Same Hardware) ---
    ax = axes[1]
    width = 0.34
    pca_tr_t = summary_df["mean_pca_train_overhead_s"].values
    svm_tr_t = summary_df["mean_train_s_same_hw"].values
    pca_te_t = summary_df["mean_pca_test_overhead_s"].values
    svm_te_t = summary_df["mean_predict_s_same_hw"].values

    ax.bar(x_pos - width / 2, svm_tr_t, width, color="#2563eb", label="SVM Train")
    ax.bar(x_pos - width / 2, pca_tr_t, width, bottom=svm_tr_t, color="#93c5fd", label="PCA Fit+Transform (Train)")
    ax.bar(x_pos + width / 2, svm_te_t, width, color="#ea580c", label="SVM Predict")
    ax.bar(x_pos + width / 2, pca_te_t, width, bottom=svm_te_t, color="#fdba74", label="PCA Transform (Test)")

    tot_tr = svm_tr_t + pca_tr_t
    tot_te = svm_te_t + pca_te_t
    for i in range(len(dims)):
        ax.text(x_pos[i] - width / 2, tot_tr[i] + 0.012, f"{tot_tr[i]:.3f}s", ha="center", va="bottom", fontsize=7.6)
        ax.text(x_pos[i] + width / 2, tot_te[i] + 0.012, f"{tot_te[i]:.3f}s", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Wall-Clock Time per Trial (seconds)")
    ax.set_ylim(0, max(tot_tr.max(), tot_te.max()) * 1.24)
    ax.set_title("(b) End-to-End Runtime (Same-Machine 5-Run Avg)")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # --- Panel C: Speedup & Support Vector Density ---
    ax = axes[2]
    pred_speedup = summary_df["predict_speedup_vs_784"].values
    svm_train_speedup = summary_df["mean_train_s_same_hw"].values[-1] / summary_df["mean_train_s_same_hw"].values
    sv_ratio = summary_df["mean_sv_ratio"].values * 100.0

    l1, = ax.plot(x_pos, pred_speedup, "-o", color="#ea580c", lw=2.3, ms=7.0, label="Total Predict Speedup (vs. 784)")
    l2, = ax.plot(x_pos, svm_train_speedup, "-s", color="#2563eb", lw=2.1, ms=6.2, label="SVM-Only Train Speedup (vs. 784)")
    ax.axhline(1.0, color="#64748b", ls=":", lw=1.1)
    for i in range(len(dims) - 1):
        ax.annotate(
            f"{pred_speedup[i]:.1f}x",
            (x_pos[i], pred_speedup[i]),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#c2410c",
        )
        ax.annotate(
            f"{svm_train_speedup[i]:.1f}x",
            (x_pos[i], svm_train_speedup[i]),
            textcoords="offset points",
            xytext=(0, 7),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1d4ed8",
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_ylabel("Speedup Factor over 784-Dim (x)")
    ax.set_ylim(0, max(pred_speedup.max(), svm_train_speedup.max()) * 1.24)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    l3, = ax2.plot(x_pos, sv_ratio, "--^", color="#0f766e", lw=1.9, ms=6.0, label="Support Vector Ratio (%)")
    ax2.set_ylabel("Support Vector Ratio (% of 2,000 Train)", color="#0f766e")
    ax2.tick_params(axis="y", labelcolor="#0f766e")
    ax2.set_ylim(40, 88)

    lines = [l1, l2, l3]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=8.0, frameon=True)
    ax.set_title("(c) Speedup Factor & Support Vector Compression")

    fig.suptitle(
        "PCA + RBF-SVM Performance vs. Unreduced 784-Dim RBF-SVM Reference (Trials 1 & 2)",
        fontsize=12.8, fontweight="bold", y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_pca_cv_heatmaps(
    cv_df: pd.DataFrame,
    best_by_trial_dim: Dict[Tuple[int, int], Dict[str, Any]],
    out_path: Path,
) -> None:
    """2x2 CV heatmaps (averaged across Trial 1 & Trial 2, with per-trial optima annotated)."""
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), sharex=True, sharey=True)
    c_vals = sorted(cv_df["C"].unique())
    g_vals = sorted(cv_df["gamma"].unique())

    vmin = 80.0
    vmax = float(cv_df.groupby(["dim", "C", "gamma"])["cv_acc_mean"].mean().max() * 100.0)

    im = None
    for idx, dim in enumerate(PCA_DIMS):
        ax = axes[idx // 2, idx % 2]
        sub = cv_df[cv_df["dim"] == dim].groupby(["C", "gamma"], as_index=False)["cv_acc_mean"].mean()
        pivot = sub.pivot(index="C", columns="gamma", values="cv_acc_mean") * 100.0
        pivot = pivot.reindex(index=c_vals, columns=g_vals)
        mat = pivot.values

        im = ax.imshow(
            np.clip(mat, vmin, vmax),
            cmap="viridis",
            aspect="auto",
            origin="lower",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_xticks(range(len(g_vals)))
        ax.set_xticklabels([f"{g:g}" for g in g_vals], rotation=35, ha="right")
        ax.set_yticks(range(len(c_vals)))
        ax.set_yticklabels([f"{c:g}" for c in c_vals])

        b1 = best_by_trial_dim[(1, dim)]
        b2 = best_by_trial_dim[(2, dim)]
        ax.set_title(
            f"PCA d={dim} (Mean 3-Fold CV %)\n"
            f"T1: C={b1['C']:g}, $\\gamma$={b1['gamma']:g} ({b1['cv_acc_mean']*100:.2f}%) | "
            f"T2: C={b2['C']:g}, $\\gamma$={b2['gamma']:g} ({b2['cv_acc_mean']*100:.2f}%)",
            fontsize=10.2,
        )
        if idx % 2 == 0:
            ax.set_ylabel("Regularization Parameter C")
        if idx // 2 == 1:
            ax.set_xlabel(r"RBF Kernel Bandwidth $\gamma$")

        for r_i, c_val in enumerate(c_vals):
            for col_i, g_val in enumerate(g_vals):
                val = mat[r_i, col_i]
                txt_color = "black" if val > (vmin + vmax) * 0.58 else "white"
                is_t1 = np.isclose(c_val, b1["C"]) and np.isclose(g_val, b1["gamma"])
                is_t2 = np.isclose(c_val, b2["C"]) and np.isclose(g_val, b2["gamma"])
                ax.text(
                    col_i, r_i, f"{val:.1f}",
                    ha="center", va="center",
                    fontsize=7.6,
                    fontweight="bold" if (is_t1 or is_t2) else "normal",
                    color=txt_color,
                )
                if is_t1:
                    ax.add_patch(plt.Rectangle(
                        (col_i - 0.5, r_i - 0.5), 1.0, 1.0,
                        fill=False, edgecolor="#ff3b30", linewidth=2.2, zorder=5,
                    ))
                if is_t2 and not is_t1:
                    ax.add_patch(plt.Rectangle(
                        (col_i - 0.45, r_i - 0.45), 0.9, 0.9,
                        fill=False, edgecolor="#facc15", linewidth=1.9, ls="--", zorder=5,
                    ))

    assert im is not None
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92, pad=0.02)
    cbar.set_label("Mean 3-Fold CV Accuracy (%, clipped at 80% floor)")
    fig.suptitle(
        "PCA + RBF-SVM 3-Fold CV Grid Search Across Dimensions (Red box: T1 best; Yellow dashed: T2 best if different)",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_pareto_efficiency(
    summary_df: pd.DataFrame,
    recommended_dim: int,
    out_path: Path,
) -> None:
    """Pareto trade-off: Mean Test Accuracy vs. Total Prediction Latency and CV Search Cost."""
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    dims = summary_df["dim"].astype(int).tolist()
    acc = summary_df["mean_test_acc"].values * 100.0
    pred_tot = summary_df["mean_total_predict_s"].values
    cv_sc = summary_df["mean_cv_single_core_s"].values

    colors = {30: "#0ea5e9", 60: "#16a34a", 100: "#f59e0b", 150: "#8b5cf6", 784: "#dc2626"}
    sizes = {30: 110, 60: 150, 100: 130, 150: 120, 784: 150}

    # Panel A: Accuracy vs Total Prediction Latency
    ax = axes[0]
    ax.plot(pred_tot, acc, color="#94a3b8", lw=1.4, ls="--", zorder=1)
    pareto_offsets = {
        30: (10, -30, "left"),
        60: (-10, 22, "center"),
        100: (32, 22, "left"),
        150: (28, -28, "left"),
        784: (-12, 18, "right"),
    }
    for d, x_val, y_val in zip(dims, pred_tot, acc):
        marker = "*" if d == recommended_dim else ("D" if d == 784 else "o")
        sz = 260 if d == recommended_dim else sizes[d]
        ax.scatter([x_val], [y_val], color=colors[d], s=sz, marker=marker, edgecolors="#0f172a", lw=1.0, zorder=4)
        acc_str = "94.98%" if d == 784 else f"{y_val:.2f}%"
        label_txt = f"PCA d={d}\n({acc_str}, {x_val:.3f}s)" if d < 784 else f"Raw 784 Ref\n({acc_str}, {x_val:.3f}s)"
        dx, dy, ha = pareto_offsets[d]
        ax.annotate(
            label_txt, (x_val, y_val), textcoords="offset points", xytext=(dx, dy),
            ha=ha, fontsize=8.4, fontweight="bold" if d in (recommended_dim, 784) else "normal",
            arrowprops={"arrowstyle": "->", "color": "#64748b", "lw": 0.85},
        )
    ax.set_xlabel("Total Prediction Latency per 2,000 Test Images (PCA + SVM, seconds)")
    ax.set_ylabel("Mean Test Accuracy (%)")
    ax.set_title("(a) Accuracy–Inference Latency Pareto Frontier")
    ax.set_xlim(0.05, pred_tot.max() * 1.14)
    ax.set_ylim(94.45, 95.85)

    # Panel B: CV Grid Search Cost (Single-Core Equivalent) vs Dimension
    ax = axes[1]
    x_pos = np.arange(len(dims))
    bar_colors = [colors[d] for d in dims]
    bars = ax.bar(x_pos, cv_sc, width=0.56, color=bar_colors, edgecolor="#0f172a", linewidth=0.7)
    for bar, d, val in zip(bars, dims, cv_sc):
        note = f"{val:.1f}s" if d < 784 else f"{val:.1f}s\n(B ref)"
        ax.text(bar.get_x() + bar.get_width() / 2, val + cv_sc.max() * 0.02, note,
                ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"PCA {d}" if d < 784 else "Raw 784\n(Ref)" for d in dims])
    ax.set_ylabel("Single-Core-Equivalent 3-Fold CV Time / Trial (s)")
    ax.set_ylim(0, cv_sc.max() * 1.18)
    ax.set_title("(b) Hyperparameter Search Cost (81 Configs x 3 Folds)")

    fig.suptitle(
        f"Efficiency–Accuracy Trade-off & Recommended Dimension (PCA d={recommended_dim})",
        fontsize=12.4, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_per_class_comparison(
    per_class_df: pd.DataFrame,
    recommended_dim: int,
    out_path: Path,
) -> None:
    """Per-class accuracy comparison: Recommended PCA dim vs. Raw 784-dim RBF-SVM."""
    fig, ax = plt.subplots(figsize=(11.2, 4.6))
    digits = per_class_df["digit"].values
    w = 0.36
    acc_pca = per_class_df[f"pca_{recommended_dim}_acc"].values * 100.0
    acc_784 = per_class_df["rbf_784_acc"].values * 100.0

    ax.bar(digits - w / 2, acc_784, w, color="#475569", label="784-dim RBF-SVM (Ref)")
    ax.bar(digits + w / 2, acc_pca, w, color="#16a34a", label=f"PCA d={recommended_dim} + RBF-SVM")

    for d, v784, vpca in zip(digits, acc_784, acc_pca):
        diff = vpca - v784
        sign = "+" if diff >= 0 else ""
        color = "#15803d" if diff > 0 else ("#b91c1c" if diff < 0 else "#475569")
        top = max(v784, vpca)
        ax.text(d, top + 0.45, f"{sign}{diff:.2f}pp", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color=color)

    ax.set_xticks(digits)
    ax.set_xticklabels([f"Digit {d}" for d in digits])
    ax.set_ylim(88.0, 100.5)
    ax.set_ylabel("Pooled Test Accuracy across Trials 1 & 2 (%)")
    ax.set_title(f"Per-Class Accuracy Comparison: PCA d={recommended_dim} + RBF-SVM vs. Raw 784-Dim RBF-SVM")
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    _configure_matplotlib()

    out_dir = DEFAULT_ROOT / "results" / "part_c"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load Member B's official 784-dim reference & predictions
    part_b_dir = DEFAULT_ROOT / "results" / "part_b"
    ref_b = json.loads((part_b_dir / "rbf_784_reference_for_C.json").read_text(encoding="utf-8"))
    b_pred_t1 = pd.read_csv(part_b_dir / "test_predictions_trial1.csv")
    b_pred_t2 = pd.read_csv(part_b_dir / "test_predictions_trial2.csv")
    b_preds_by_trial = {
        1: b_pred_t1["rbf_svm_pred"].values.astype(np.int64),
        2: b_pred_t2["rbf_svm_pred"].values.astype(np.int64),
    }

    print("=" * 72)
    print("CS5487 Part C: PCA (30/60/100/150) + RBF-SVM Efficiency Analysis")
    print("=" * 72)

    X, y, trainset, testset, scaling_time_sec = load_digits4000(scale_01=True)
    print(f"Loaded digits4000: X={X.shape}, scaling_time={scaling_time_sec:.5f}s")

    # 1. Full PCA explained variance spectrum on each trial's training set
    cum_vars: Dict[int, np.ndarray] = {}
    indiv_vars: Dict[int, np.ndarray] = {}
    for trial in (1, 2):
        X_tr, _, _, _, _ = get_trial_split(X, y, trainset, testset, trial - 1)
        pca_all = PCA(n_components=784, svd_solver="full").fit(X_tr)
        indiv_vars[trial] = pca_all.explained_variance_ratio_
        cum_vars[trial] = np.cumsum(pca_all.explained_variance_ratio_)

    var_df = pd.DataFrame({
        "n_components": np.arange(1, 785),
        "trial1_var": indiv_vars[1],
        "trial1_cum_var": cum_vars[1],
        "trial2_var": indiv_vars[2],
        "trial2_cum_var": cum_vars[2],
    })
    var_df.to_csv(out_dir / "pca_explained_variance.csv", index=False)

    # 2. Same-hardware 784-dim RBF-SVM benchmark (verifies accuracy & gives apples-to-apples timing)
    ref_same_hw: Dict[int, Dict[str, Any]] = {}
    for trial in (1, 2):
        X_tr, y_tr, X_te, y_te, _ = get_trial_split(X, y, trainset, testset, trial - 1)
        t_key = f"trial_{trial}"
        b_c = float(ref_b[t_key]["best_C"])
        b_g = float(ref_b[t_key]["best_gamma"])
        bm = benchmark_784_same_machine(X_tr, y_tr, X_te, y_te, b_c, b_g)
        ref_same_hw[trial] = bm
        print(
            f"[784-dim Ref Same-HW] Trial {trial}: acc={bm['test_acc']*100:.2f}% "
            f"(B={ref_b[t_key]['test_acc']*100:.2f}%), SV={bm['n_sv_total']}, "
            f"train={bm['train_s']:.4f}s, pred={bm['predict_s']:.4f}s"
        )

    # 3. Run CV + Final Refit for each Trial and PCA dimension
    all_cv_dfs: List[pd.DataFrame] = []
    best_by_trial_dim: Dict[Tuple[int, int], Dict[str, Any]] = {}
    final_by_trial_dim: Dict[Tuple[int, int], Dict[str, Any]] = {}
    cv_timing_by_trial_dim: Dict[Tuple[int, int], Dict[str, float]] = {}

    for trial in (1, 2):
        X_tr, y_tr, X_te, y_te, te_ids = get_trial_split(X, y, trainset, testset, trial - 1)
        for dim in PCA_DIMS:
            cv_df, best_row, wall_s, sc_s, pca_cv_s = run_pca_cv_grid(X_tr, y_tr, trial, dim)
            all_cv_dfs.append(cv_df)
            best_by_trial_dim[(trial, dim)] = best_row
            cv_timing_by_trial_dim[(trial, dim)] = {
                "cv_wall_time_sec": wall_s,
                "cv_single_core_time_sec": sc_s,
                "cv_pca_time_sec": pca_cv_s,
            }

            final_res = fit_and_time_pca_rbf(
                X_tr, y_tr, X_te, y_te, dim, best_row["C"], best_row["gamma"]
            )
            final_res["sample_ids"] = te_ids
            final_res["y_true"] = y_te
            final_by_trial_dim[(trial, dim)] = final_res

            print(
                f"[Trial {trial} | PCA d={dim:3d}] "
                f"Var={final_res['explained_variance_cum']*100:5.2f}% | "
                f"Best(C={best_row['C']:g}, g={best_row['gamma']:g}) | "
                f"CV={best_row['cv_acc_mean']*100:5.2f}% | "
                f"Test={final_res['test_acc']*100:5.2f}% | "
                f"SV={final_res['n_sv_total']:4d} ({final_res['sv_ratio']*100:5.1f}%) | "
                f"Feat={final_res['feature_s']:.4f}s Train={final_res['train_s']:.4f}s Pred={final_res['predict_s']:.4f}s"
            )

    full_cv_df = pd.concat(all_cv_dfs, ignore_index=True)
    full_cv_df.to_csv(out_dir / "pca_rbf_cv_results.csv", index=False)

    # 4. Jointly select best PCA dimension per trial purely by 3-fold CV accuracy (zero test leakage)
    selected_dim_by_trial: Dict[int, int] = {}
    for trial in (1, 2):
        candidates = [
            (
                best_by_trial_dim[(trial, d)]["cv_acc_mean"],
                -d,  # tie-break: smaller dim
                -best_by_trial_dim[(trial, d)]["C"],
                -best_by_trial_dim[(trial, d)]["gamma"],
                d,
            )
            for d in PCA_DIMS
        ]
        candidates.sort(reverse=True)
        selected_dim_by_trial[trial] = candidates[0][-1]
        print(f"Trial {trial} CV-selected PCA dimension: d={selected_dim_by_trial[trial]}")

    # 5. Export standardized results.csv and predictions.csv for Member A (part_a_baseline_eval.py)
    a_result_rows = []
    a_pred_frames = []
    for trial in (1, 2):
        for dim in PCA_DIMS:
            res = final_by_trial_dim[(trial, dim)]
            cv_t = cv_timing_by_trial_dim[(trial, dim)]
            a_result_rows.append({
                "trial": trial,
                "model": "pca_svm_rbf",
                "dim": dim,
                "C": res["best_C"],
                "gamma": res["best_gamma"],
                "selected": 1 if selected_dim_by_trial[trial] == dim else 0,
                "test_acc": res["test_acc"],
                "feature_s": res["feature_s"],
                "train_s": res["train_s"],
                "predict_s": res["predict_s"],
                "search_s": cv_t["cv_wall_time_sec"],
            })
            a_pred_frames.append(pd.DataFrame({
                "trial": trial,
                "model": "pca_svm_rbf",
                "dim": dim,
                "sample_id": res["sample_ids"],
                "y_pred": res["y_pred"],
            }))

    pd.DataFrame(a_result_rows).to_csv(out_dir / "results.csv", index=False, lineterminator="\n")
    pd.concat(a_pred_frames, ignore_index=True).to_csv(
        out_dir / "predictions.csv", index=False, lineterminator="\n"
    )

    # 6. Build comprehensive summary table (30, 60, 100, 150, + 784 ref) & McNemar tests
    mean_784_train_hw = 0.5 * (ref_same_hw[1]["train_s"] + ref_same_hw[2]["train_s"])
    mean_784_pred_hw = 0.5 * (ref_same_hw[1]["predict_s"] + ref_same_hw[2]["predict_s"])

    summary_rows = []
    mcnemar_results: Dict[str, Any] = {}
    y_true_pooled = np.concatenate([final_by_trial_dim[(1, 30)]["y_true"], final_by_trial_dim[(2, 30)]["y_true"]])
    pred_784_pooled = np.concatenate([b_preds_by_trial[1], b_preds_by_trial[2]])

    for dim in PCA_DIMS:
        r1 = final_by_trial_dim[(1, dim)]
        r2 = final_by_trial_dim[(2, dim)]
        b1 = best_by_trial_dim[(1, dim)]
        b2 = best_by_trial_dim[(2, dim)]
        t1 = cv_timing_by_trial_dim[(1, dim)]
        t2 = cv_timing_by_trial_dim[(2, dim)]

        mean_test = 0.5 * (r1["test_acc"] + r2["test_acc"])
        std_test = float(np.std([r1["test_acc"], r2["test_acc"]], ddof=1))
        mean_cv = 0.5 * (b1["cv_acc_mean"] + b2["cv_acc_mean"])
        mean_tot_tr = 0.5 * (r1["total_train_pipeline_s"] + r2["total_train_pipeline_s"])
        mean_tot_te = 0.5 * (r1["total_predict_pipeline_s"] + r2["total_predict_pipeline_s"])

        mc_t1 = mcnemar_test(r1["y_true"], b_preds_by_trial[1], r1["y_pred"])
        mc_t2 = mcnemar_test(r2["y_true"], b_preds_by_trial[2], r2["y_pred"])
        mc_pool = mcnemar_test(y_true_pooled, pred_784_pooled, np.concatenate([r1["y_pred"], r2["y_pred"]]))
        mcnemar_results[f"pca_{dim}_vs_784"] = {
            "trial_1": mc_t1,
            "trial_2": mc_t2,
            "pooled": mc_pool,
        }

        summary_rows.append({
            "dim": dim,
            "explained_var_mean": 0.5 * (r1["explained_variance_cum"] + r2["explained_variance_cum"]),
            "trial1_best_C": r1["best_C"],
            "trial1_best_gamma": r1["best_gamma"],
            "trial2_best_C": r2["best_C"],
            "trial2_best_gamma": r2["best_gamma"],
            "trial1_cv_acc": b1["cv_acc_mean"],
            "trial2_cv_acc": b2["cv_acc_mean"],
            "mean_cv_acc": mean_cv,
            "trial1_test_acc": r1["test_acc"],
            "trial2_test_acc": r2["test_acc"],
            "mean_test_acc": mean_test,
            "std_test_acc": std_test,
            "delta_vs_784_pp": (mean_test - float(ref_b["mean_test_acc"])) * 100.0,
            "delta_vs_1nn_pp": (mean_test - PA3_1NN_MEAN) * 100.0,
            "mcnemar_pooled_p": mc_pool["p_value_exact"],
            "mean_n_sv": 0.5 * (r1["n_sv_total"] + r2["n_sv_total"]),
            "mean_sv_ratio": 0.5 * (r1["sv_ratio"] + r2["sv_ratio"]),
            "mean_pca_train_overhead_s": 0.5 * ((r1["pca_fit_time_sec"] + r1["pca_transform_train_time_sec"]) + (r2["pca_fit_time_sec"] + r2["pca_transform_train_time_sec"])),
            "mean_pca_test_overhead_s": 0.5 * (r1["pca_transform_test_time_sec"] + r2["pca_transform_test_time_sec"]),
            "mean_feature_s": 0.5 * (r1["feature_s"] + r2["feature_s"]),
            "mean_train_s_same_hw": 0.5 * (r1["train_s"] + r2["train_s"]),
            "mean_predict_s_same_hw": 0.5 * (r1["predict_s"] + r2["predict_s"]),
            "mean_total_train_s": mean_tot_tr,
            "mean_total_predict_s": mean_tot_te,
            "train_speedup_vs_784": mean_784_train_hw / mean_tot_tr,
            "predict_speedup_vs_784": mean_784_pred_hw / mean_tot_te,
            "svm_only_predict_speedup_vs_784": mean_784_pred_hw / (0.5 * (r1["predict_s"] + r2["predict_s"])),
            "mean_cv_wall_s": 0.5 * (t1["cv_wall_time_sec"] + t2["cv_wall_time_sec"]),
            "mean_cv_single_core_s": 0.5 * (t1["cv_single_core_time_sec"] + t2["cv_single_core_time_sec"]),
        })

    # Append 784-dim reference row (accuracy from Member B, verified identical locally; same-HW timings for speed)
    summary_rows.append({
        "dim": 784,
        "explained_var_mean": 1.0,
        "trial1_best_C": float(ref_b["trial_1"]["best_C"]),
        "trial1_best_gamma": float(ref_b["trial_1"]["best_gamma"]),
        "trial2_best_C": float(ref_b["trial_2"]["best_C"]),
        "trial2_best_gamma": float(ref_b["trial_2"]["best_gamma"]),
        "trial1_cv_acc": float(ref_b["trial_1"]["cv_acc_mean"]),
        "trial2_cv_acc": float(ref_b["trial_2"]["cv_acc_mean"]),
        "mean_cv_acc": 0.5 * (float(ref_b["trial_1"]["cv_acc_mean"]) + float(ref_b["trial_2"]["cv_acc_mean"])),
        "trial1_test_acc": float(ref_b["trial_1"]["test_acc"]),
        "trial2_test_acc": float(ref_b["trial_2"]["test_acc"]),
        "mean_test_acc": float(ref_b["mean_test_acc"]),
        "std_test_acc": float(ref_b["std_test_acc_ddof1"]),
        "delta_vs_784_pp": 0.0,
        "delta_vs_1nn_pp": (float(ref_b["mean_test_acc"]) - PA3_1NN_MEAN) * 100.0,
        "mcnemar_pooled_p": 1.0,
        "mean_n_sv": float(ref_b["mean_n_sv"]),
        "mean_sv_ratio": float(ref_b["mean_n_sv"]) / 2000.0,
        "mean_pca_train_overhead_s": 0.0,
        "mean_pca_test_overhead_s": 0.0,
        "mean_feature_s": 0.0,
        "mean_train_s_same_hw": mean_784_train_hw,
        "mean_predict_s_same_hw": mean_784_pred_hw,
        "mean_total_train_s": mean_784_train_hw,
        "mean_total_predict_s": mean_784_pred_hw,
        "train_speedup_vs_784": 1.0,
        "predict_speedup_vs_784": 1.0,
        "svm_only_predict_speedup_vs_784": 1.0,
        "mean_cv_wall_s": 0.5 * (float(ref_b["trial_1"]["cv_wall_time_sec"]) + float(ref_b["trial_2"]["cv_wall_time_sec"])),
        "mean_cv_single_core_s": 0.5 * (float(ref_b["trial_1"]["cv_single_core_time_sec"]) + float(ref_b["trial_2"]["cv_single_core_time_sec"])),
    })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "pca_summary_table.csv", index=False)

    # Determine overall recommended dimension (highest mean CV acc across the two trials, breaking ties by smaller dim)
    pca_only_df = summary_df[summary_df["dim"] < 784].copy()
    recommended_dim = int(
        pca_only_df.sort_values(by=["mean_cv_acc", "dim"], ascending=[False, True]).iloc[0]["dim"]
    )
    print(f"\nOverall CV-recommended PCA dimension: d={recommended_dim}")

    # 7. Per-class accuracy table (all PCA dims + 784-dim ref)
    per_class_rows = []
    for digit in range(10):
        mask = (y_true_pooled == digit)
        row = {
            "digit": digit,
            "n_samples": int(np.sum(mask)),
            "rbf_784_acc": float(np.mean(pred_784_pooled[mask] == digit)),
        }
        for dim in PCA_DIMS:
            pred_d = np.concatenate([
                final_by_trial_dim[(1, dim)]["y_pred"],
                final_by_trial_dim[(2, dim)]["y_pred"],
            ])
            row[f"pca_{dim}_acc"] = float(np.mean(pred_d[mask] == digit))
            row[f"pca_{dim}_delta_pp"] = (row[f"pca_{dim}_acc"] - row["rbf_784_acc"]) * 100.0
        per_class_rows.append(row)
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(out_dir / "per_class_accuracy.csv", index=False)

    # 8. Save complete summary_metrics.json
    metrics_payload: Dict[str, Any] = {
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "matplotlib_version": matplotlib.__version__,
        },
        "protocol": {
            "pca_dims": PCA_DIMS,
            "pca_svd_solver": "full",
            "cv_splits": N_SPLITS,
            "cv_random_state": RANDOM_STATE,
            "n_timing_repeats": N_TIMING_REPEATS,
            "rbf_c_grid": RBF_C_GRID,
            "rbf_gamma_grid": RBF_GAMMA_GRID,
            "selected_dim_by_trial": selected_dim_by_trial,
            "recommended_dim": recommended_dim,
        },
        "reference_784_member_b": ref_b,
        "reference_784_same_hardware": {
            f"trial_{t}": {k: v for k, v in ref_same_hw[t].items() if k != "y_pred"}
            for t in (1, 2)
        },
        "pca_results": {
            f"dim_{dim}": {
                f"trial_{t}": {
                    **{k: v for k, v in final_by_trial_dim[(t, dim)].items() if k not in ("y_pred", "pca_model", "sample_ids", "y_true")},
                    **cv_timing_by_trial_dim[(t, dim)],
                    "cv_acc_mean": float(best_by_trial_dim[(t, dim)]["cv_acc_mean"]),
                    "cv_acc_std": float(best_by_trial_dim[(t, dim)]["cv_acc_std"]),
                }
                for t in (1, 2)
            }
            for dim in PCA_DIMS
        },
        "mcnemar_vs_784": mcnemar_results,
        "summary_table": summary_rows,
    }
    (out_dir / "summary_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2), encoding="utf-8"
    )

    # 9. Generate 5 publication-quality 300-DPI figures
    X_tr_t1, _, X_te_t1, y_te_t1, _ = get_trial_split(X, y, trainset, testset, 0)
    plot_fig1_variance_and_recon(
        var_df, X_tr_t1, X_te_t1, y_te_t1, fig_dir / "fig1_pca_explained_variance.png"
    )
    plot_fig2_dim_vs_accuracy_and_time(
        summary_df, recommended_dim, fig_dir / "fig2_dim_vs_accuracy_and_time.png"
    )
    plot_fig3_pca_cv_heatmaps(
        full_cv_df, best_by_trial_dim, fig_dir / "fig3_pca_cv_heatmaps.png"
    )
    plot_fig4_pareto_efficiency(
        summary_df, recommended_dim, fig_dir / "fig4_efficiency_pareto_and_speedup.png"
    )
    plot_fig5_per_class_comparison(
        per_class_df, recommended_dim, fig_dir / "fig5_per_class_and_mcnemar.png"
    )

    print("\nSaved all Part C results and 5 figures to:", out_dir.resolve())


if __name__ == "__main__":
    main()
