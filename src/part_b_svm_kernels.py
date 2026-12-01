"""Member B: 784-dim Linear SVM vs RBF-SVM Kernel Comparison on digits4000.

Implements the frozen experimental protocol from the CS5487 Project Proposal:
- Pixels scaled deterministically to [0, 1]
- Trial 1 and Trial 2 evaluated independently (no test leakage)
- 3-fold stratified CV within each 2,000-sample training set
- Linear SVM (LIBSVM OvO) across a logarithmic C grid
- RBF-SVM (LIBSVM OvO) across a 9x9 logarithmic (C, gamma) grid
- Supplementary One-vs-All (OvA) ablation matching PA-3's 1-vs-all discussion
- Paired McNemar's significance tests, confusion analysis, and 6 publication figures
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
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC

from data_utils import DEFAULT_ROOT, get_trial_split, load_digits4000, vec_to_image


# ---------------------------------------------------------------------------
# Frozen Experimental Configuration
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
N_SPLITS = 3
N_TIMING_REPEATS = 5

LINEAR_C_GRID = [
    1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1,
    1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0,
]

RBF_C_GRID = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
RBF_GAMMA_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]

OVA_LINEAR_C_GRID = [1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 10.0, 100.0]
OVA_RBF_C_GRID = [0.1, 1.0, 3.0, 10.0, 30.0, 100.0]
OVA_RBF_GAMMA_GRID = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]

# Reference 1-NN baseline supplied in PA-3-courseproject.pdf (Section 2)
PA3_1NN_BASELINE = {
    "trial_1": 0.9135,
    "trial_2": 0.9185,
    "mean": 0.9160,
    "std_ddof1": 0.0035355339059327372,
    "std_reported_in_pdf": 0.0035,
}


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def _build_svc(kernel: str, C: float, gamma: float | None = None) -> SVC:
    if kernel == "linear":
        return SVC(kernel="linear", C=float(C), cache_size=500)
    if kernel == "rbf":
        return SVC(kernel="rbf", C=float(C), gamma=float(gamma), cache_size=500)
    raise ValueError(f"Unsupported kernel: {kernel}")


def _eval_single_fold(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    kernel: str,
    C: float,
    gamma: float | None,
    ova: bool,
) -> Dict[str, Any]:
    X_f_tr, y_f_tr = X_tr[train_idx], y_tr[train_idx]
    X_f_val, y_f_val = X_tr[val_idx], y_tr[val_idx]

    base = _build_svc(kernel, C, gamma)
    clf = OneVsRestClassifier(base) if ova else base

    t0 = time.perf_counter()
    clf.fit(X_f_tr, y_f_tr)
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    val_pred = clf.predict(X_f_val)
    val_time = time.perf_counter() - t1

    tr_pred = clf.predict(X_f_tr)

    if ova:
        n_sv = int(sum(int(est.n_support_.sum()) for est in clf.estimators_))
    else:
        n_sv = int(clf.n_support_.sum())

    return {
        "val_acc": float(accuracy_score(y_f_val, val_pred)),
        "train_acc": float(accuracy_score(y_f_tr, tr_pred)),
        "n_sv": n_sv,
        "sv_ratio": float(n_sv / len(X_f_tr)),
        "fit_time_sec": float(fit_time),
        "val_time_sec": float(val_time),
    }


def run_cv_grid(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    trial_num: int,
    kernel: str,
    c_grid: List[float],
    gamma_grid: List[float] | None = None,
    ova: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any], float, float]:
    """Run 3-fold stratified CV on a single trial's training set."""
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    splits = list(skf.split(X_tr, y_tr))

    configs: List[Tuple[float, float | None]] = []
    if kernel == "linear":
        for c in c_grid:
            configs.append((float(c), None))
    else:
        assert gamma_grid is not None
        for c in c_grid:
            for g in gamma_grid:
                configs.append((float(c), float(g)))

    tasks = []
    for cfg_idx, (c, g) in enumerate(configs):
        for fold_idx, (tr_i, val_i) in enumerate(splits):
            tasks.append((cfg_idx, fold_idx, c, g, tr_i, val_i))

    t_wall_start = time.perf_counter()
    fold_outputs = joblib.Parallel(n_jobs=-1)(
        joblib.delayed(_eval_single_fold)(
            X_tr, y_tr, tr_i, val_i, kernel, c, g, ova
        )
        for (_, _, c, g, tr_i, val_i) in tasks
    )
    cv_wall_time = time.perf_counter() - t_wall_start

    grouped: Dict[int, List[Dict[str, Any]]] = {i: [] for i in range(len(configs))}
    for (cfg_idx, fold_idx, c, g, _, _), res in zip(tasks, fold_outputs):
        res["fold"] = fold_idx + 1
        grouped[cfg_idx].append(res)

    rows = []
    cum_single_core_time = 0.0
    for cfg_idx, (c, g) in enumerate(configs):
        f_list = grouped[cfg_idx]
        val_accs = [r["val_acc"] for r in f_list]
        tr_accs = [r["train_acc"] for r in f_list]
        sv_counts = [r["n_sv"] for r in f_list]
        sv_ratios = [r["sv_ratio"] for r in f_list]
        fit_times = [r["fit_time_sec"] for r in f_list]
        val_times = [r["val_time_sec"] for r in f_list]

        cfg_single_core = float(sum(fit_times) + sum(val_times))
        cum_single_core_time += cfg_single_core

        rows.append(
            {
                "trial": trial_num,
                "scheme": "OvA" if ova else "OvO",
                "kernel": kernel,
                "C": c,
                "gamma": g if g is not None else np.nan,
                "cv_acc_mean": float(np.mean(val_accs)),
                "cv_acc_std": float(np.std(val_accs, ddof=1)),
                "train_acc_mean": float(np.mean(tr_accs)),
                "train_acc_std": float(np.std(tr_accs, ddof=1)),
                "n_sv_mean": float(np.mean(sv_counts)),
                "sv_ratio_mean": float(np.mean(sv_ratios)),
                "fit_time_mean_sec": float(np.mean(fit_times)),
                "val_time_mean_sec": float(np.mean(val_times)),
                "fold1_val_acc": val_accs[0],
                "fold2_val_acc": val_accs[1],
                "fold3_val_acc": val_accs[2],
            }
        )

    df = pd.DataFrame(rows)
    # Deterministic selection: highest CV mean acc, tie-break by smallest C then smallest gamma
    df_sorted = df.sort_values(
        by=["cv_acc_mean", "C", "gamma"],
        ascending=[False, True, True],
        na_position="first",
    ).reset_index(drop=True)
    best_row = df_sorted.iloc[0].to_dict()
    return df, best_row, float(cv_wall_time), float(cum_single_core_time)


def fit_and_evaluate_final(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    kernel: str,
    C: float,
    gamma: float | None = None,
    ova: bool = False,
    repeats: int = N_TIMING_REPEATS,
) -> Dict[str, Any]:
    """Fit final model on all 2,000 training samples and evaluate on test set."""
    train_times: List[float] = []
    pred_times: List[float] = []
    final_clf = None
    y_pred = None

    for _ in range(repeats):
        base = _build_svc(kernel, C, gamma)
        clf = OneVsRestClassifier(base) if ova else base

        t0 = time.perf_counter()
        clf.fit(X_tr, y_tr)
        train_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        preds = clf.predict(X_te)
        pred_times.append(time.perf_counter() - t1)

        final_clf = clf
        y_pred = preds

    assert final_clf is not None and y_pred is not None
    y_train_pred = final_clf.predict(X_tr)

    test_acc = float(accuracy_score(y_te, y_pred))
    train_acc = float(accuracy_score(y_tr, y_train_pred))
    cm = confusion_matrix(y_te, y_pred, labels=list(range(10)))
    per_class_acc = (np.diag(cm) / cm.sum(axis=1)).tolist()

    if ova:
        per_binary_sv = [int(est.n_support_.sum()) for est in final_clf.estimators_]
        total_sv = int(sum(per_binary_sv))
        sv_per_class = None
    else:
        total_sv = int(final_clf.n_support_.sum())
        sv_per_class = [int(v) for v in final_clf.n_support_.tolist()]

    return {
        "test_acc": test_acc,
        "test_error_rate": float(1.0 - test_acc),
        "n_errors": int(np.sum(y_pred != y_te)),
        "train_acc": train_acc,
        "train_time_mean_sec": float(np.mean(train_times)),
        "train_time_std_sec": float(np.std(train_times, ddof=1)),
        "pred_time_mean_sec": float(np.mean(pred_times)),
        "pred_time_std_sec": float(np.std(pred_times, ddof=1)),
        "n_sv_total": total_sv,
        "sv_pct_of_train": float(100.0 * total_sv / len(X_tr)),
        "sv_per_class": sv_per_class,
        "per_class_acc": [float(a) for a in per_class_acc],
        "confusion_matrix": cm.tolist(),
        "y_pred": y_pred,
    }


def mcnemar_stats(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> Dict[str, Any]:
    """Paired McNemar test comparing Model A (Linear) vs Model B (RBF)."""
    correct_a = pred_a == y_true
    correct_b = pred_b == y_true
    n11 = int(np.sum(correct_a & correct_b))
    n00 = int(np.sum((~correct_a) & (~correct_b)))
    b_a_wrong_b_right = int(np.sum((~correct_a) & correct_b))
    c_a_right_b_wrong = int(np.sum(correct_a & (~correct_b)))

    n_discordant = b_a_wrong_b_right + c_a_right_b_wrong
    if n_discordant == 0:
        p_exact = 1.0
        chi2_cc = 0.0
    else:
        p_exact = float(
            binomtest(min(b_a_wrong_b_right, c_a_right_b_wrong), n_discordant, 0.5).pvalue
        )
        chi2_cc = float(
            (max(0.0, abs(b_a_wrong_b_right - c_a_right_b_wrong) - 1.0) ** 2)
            / n_discordant
        )

    return {
        "n_samples": int(len(y_true)),
        "both_correct": n11,
        "both_wrong": n00,
        "linear_wrong_rbf_right": b_a_wrong_b_right,
        "linear_right_rbf_wrong": c_a_right_b_wrong,
        "net_rbf_gain_samples": b_a_wrong_b_right - c_a_right_b_wrong,
        "exact_two_sided_p": p_exact,
        "mcnemar_chi2_continuity": chi2_cc,
    }


# ---------------------------------------------------------------------------
# Plotting Functions (Publication Quality, 300 DPI)
# ---------------------------------------------------------------------------
def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_fig1_linear_cv(
    lin_cv_df: pd.DataFrame,
    best_lin: Dict[int, Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    colors = {1: "#1f77b4", 2: "#d62728"}

    ax = axes[0]
    for t in (1, 2):
        sub = lin_cv_df[lin_cv_df["trial"] == t].sort_values("C")
        c_vals = sub["C"].values
        cv_mean = sub["cv_acc_mean"].values * 100.0
        cv_std = sub["cv_acc_std"].values * 100.0
        tr_mean = sub["train_acc_mean"].values * 100.0

        ax.plot(
            c_vals, cv_mean, "-o", color=colors[t], lw=2.0, ms=4.5,
            label=f"Trial {t} 3-fold CV",
        )
        ax.fill_between(
            c_vals, cv_mean - cv_std, cv_mean + cv_std,
            color=colors[t], alpha=0.14,
        )
        ax.plot(
            c_vals, tr_mean, "--", color=colors[t], lw=1.3, alpha=0.75,
            label=f"Trial {t} Train Fold",
        )

        c_star = float(best_lin[t]["C"])
        acc_star = float(best_lin[t]["cv_acc_mean"]) * 100.0
        ax.scatter(
            [c_star], [acc_star], s=130, marker="*", zorder=6,
            color=colors[t], edgecolor="black", linewidth=0.8,
            label=f"Trial {t} Best C={c_star:g} ({acc_star:.2f}%)",
        )

    ax.set_xscale("log")
    ax.set_xlabel("Regularization Parameter C (log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) Linear SVM: 3-Fold CV & Training Accuracy vs. C")
    ax.set_ylim(55, 102)
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=8.2)

    ax2 = axes[1]
    for t in (1, 2):
        sub = lin_cv_df[lin_cv_df["trial"] == t].sort_values("C")
        c_vals = sub["C"].values
        sv_pct = sub["sv_ratio_mean"].values * 100.0
        ax2.plot(
            c_vals, sv_pct, "-s", color=colors[t], lw=2.0, ms=4.5,
            label=f"Trial {t} Mean SV % (fold train N=1333)",
        )
        c_star = float(best_lin[t]["C"])
        sv_star = float(best_lin[t]["sv_ratio_mean"]) * 100.0
        ax2.axvline(c_star, color=colors[t], ls=":", lw=1.3, alpha=0.8)
        ax2.scatter(
            [c_star], [sv_star], s=110, marker="*", zorder=6,
            color=colors[t], edgecolor="black", linewidth=0.8,
        )

    ax2.set_xscale("log")
    ax2.set_xlabel("Regularization Parameter C (log scale)")
    ax2.set_ylabel("Support Vectors (% of Fold Training Set)")
    ax2.set_title("(b) Linear SVM: Support Vector Ratio vs. C")
    ax2.set_ylim(30, 103)
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_rbf_heatmaps(
    rbf_cv_df: pd.DataFrame,
    best_rbf: Dict[int, Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4), sharey=True)
    c_vals = sorted(rbf_cv_df["C"].unique())
    g_vals = sorted(rbf_cv_df["gamma"].unique())

    vmin = 80.0
    vmax = float(rbf_cv_df["cv_acc_mean"].max() * 100.0)

    im = None
    for idx, t in enumerate((1, 2)):
        ax = axes[idx]
        sub = rbf_cv_df[rbf_cv_df["trial"] == t]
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
        ax.set_xlabel(r"RBF Kernel Bandwidth $\gamma$")
        if idx == 0:
            ax.set_ylabel("Regularization Parameter C")
        c_star = float(best_rbf[t]["C"])
        g_star = float(best_rbf[t]["gamma"])
        ax.set_title(
            f"Trial {t}: 3-Fold CV Accuracy (%)\n"
            f"Best: C={c_star:g}, $\\gamma$={g_star:g} ({best_rbf[t]['cv_acc_mean']*100:.2f}%)"
        )

        for r_i, c_val in enumerate(c_vals):
            for col_i, g_val in enumerate(g_vals):
                val = mat[r_i, col_i]
                txt_color = "black" if val > (vmin + vmax) * 0.58 else "white"
                is_best = np.isclose(c_val, c_star) and np.isclose(g_val, g_star)
                ax.text(
                    col_i, r_i, f"{val:.1f}",
                    ha="center", va="center",
                    fontsize=7.6,
                    fontweight="bold" if is_best else "normal",
                    color=txt_color,
                )
                if is_best:
                    rect = plt.Rectangle(
                        (col_i - 0.5, r_i - 0.5), 1.0, 1.0,
                        fill=False, edgecolor="#ff3b30", linewidth=2.3, zorder=5,
                    )
                    ax.add_patch(rect)

    assert im is not None
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.92, pad=0.02)
    cbar.set_label("3-Fold CV Accuracy (clipped at 80% floor)")

    fig.suptitle("RBF-SVM 3-Fold Cross-Validation Accuracy Grid Search (784-dim Pixels)", fontsize=12.5, fontweight="bold", y=1.02)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig3_rbf_slices(
    rbf_cv_df: pd.DataFrame,
    best_rbf: Dict[int, Dict[str, Any]],
    best_lin: Dict[int, Dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))
    colors = {1: "#1f77b4", 2: "#d62728"}

    # Left: sweep gamma at each trial's best C*
    ax = axes[0]
    for t in (1, 2):
        c_star = float(best_rbf[t]["C"])
        g_star = float(best_rbf[t]["gamma"])
        sub = rbf_cv_df[(rbf_cv_df["trial"] == t) & (np.isclose(rbf_cv_df["C"], c_star))].sort_values("gamma")
        g_vals = sub["gamma"].values
        cv_m = sub["cv_acc_mean"].values * 100.0
        cv_s = sub["cv_acc_std"].values * 100.0
        tr_m = sub["train_acc_mean"].values * 100.0

        ax.plot(g_vals, cv_m, "-o", color=colors[t], lw=2.0, ms=4.5,
                label=f"T{t} CV (C*={c_star:g})")
        ax.fill_between(g_vals, cv_m - cv_s, cv_m + cv_s, color=colors[t], alpha=0.14)
        ax.plot(g_vals, tr_m, "--", color=colors[t], lw=1.3, alpha=0.75,
                label=f"T{t} Train (C*={c_star:g})")

        acc_star = float(best_rbf[t]["cv_acc_mean"]) * 100.0
        ax.scatter([g_star], [acc_star], s=130, marker="*", zorder=6,
                   color=colors[t], edgecolor="black", lw=0.8)

        lin_acc = float(best_lin[t]["cv_acc_mean"]) * 100.0
        ax.axhline(lin_acc, color=colors[t], ls=":", lw=1.4, alpha=0.85,
                   label=f"T{t} Best Linear CV ({lin_acc:.2f}%)")

    ax.set_xscale("log")
    ax.set_xlabel(r"RBF Kernel Bandwidth $\gamma$ (log scale)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(r"(a) Sensitivity to $\gamma$ at Trial-Optimal $C^*$")
    ax.set_ylim(50, 102)
    ax.grid(True, which="both", ls=":", alpha=0.45)
    ax.legend(loc="lower left", frameon=True, fontsize=7.8)

    # Right: sweep C at each trial's best gamma*
    ax2 = axes[1]
    for t in (1, 2):
        c_star = float(best_rbf[t]["C"])
        g_star = float(best_rbf[t]["gamma"])
        sub = rbf_cv_df[(rbf_cv_df["trial"] == t) & (np.isclose(rbf_cv_df["gamma"], g_star))].sort_values("C")
        c_vals = sub["C"].values
        cv_m = sub["cv_acc_mean"].values * 100.0
        cv_s = sub["cv_acc_std"].values * 100.0
        tr_m = sub["train_acc_mean"].values * 100.0

        ax2.plot(c_vals, cv_m, "-o", color=colors[t], lw=2.0, ms=4.5,
                 label=f"T{t} CV ($\\gamma^*$={g_star:g})")
        ax2.fill_between(c_vals, cv_m - cv_s, cv_m + cv_s, color=colors[t], alpha=0.14)
        ax2.plot(c_vals, tr_m, "--", color=colors[t], lw=1.3, alpha=0.75,
                 label=f"T{t} Train ($\\gamma^*$={g_star:g})")

        acc_star = float(best_rbf[t]["cv_acc_mean"]) * 100.0
        ax2.scatter([c_star], [acc_star], s=130, marker="*", zorder=6,
                    color=colors[t], edgecolor="black", lw=0.8)

    ax2.set_xscale("log")
    ax2.set_xlabel("Regularization Parameter C (log scale)")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title(r"(b) Sensitivity to $C$ at Trial-Optimal $\gamma^*$")
    ax2.set_ylim(50, 102)
    ax2.grid(True, which="both", ls=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig4_comparison_per_class(
    summary: Dict[str, Any],
    per_class_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.0, 1.45]})

    # Left: Overall test accuracy bar chart
    ax = axes[0]
    labels = ["Trial 1", "Trial 2", "Mean"]
    x = np.arange(len(labels))
    w = 0.25

    knn_vals = [
        PA3_1NN_BASELINE["trial_1"] * 100.0,
        PA3_1NN_BASELINE["trial_2"] * 100.0,
        PA3_1NN_BASELINE["mean"] * 100.0,
    ]
    lin_vals = [
        summary["linear_svm_ovo"]["trial_1"]["test_acc"] * 100.0,
        summary["linear_svm_ovo"]["trial_2"]["test_acc"] * 100.0,
        summary["linear_svm_ovo"]["mean_test_acc"] * 100.0,
    ]
    rbf_vals = [
        summary["rbf_svm_ovo"]["trial_1"]["test_acc"] * 100.0,
        summary["rbf_svm_ovo"]["trial_2"]["test_acc"] * 100.0,
        summary["rbf_svm_ovo"]["mean_test_acc"] * 100.0,
    ]

    b1 = ax.bar(x - w, knn_vals, w, label="1-NN Baseline (PA-3)", color="#7f7f7f")
    b2 = ax.bar(x, lin_vals, w, label="Linear SVM (784-d)", color="#2b7bba")
    b3 = ax.bar(x + w, rbf_vals, w, label="RBF-SVM (784-d)", color="#d95f02")

    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, h + 0.15,
                f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(86.0, 99.5)
    ax.set_ylabel("Test Accuracy (%)")
    ax.set_title("(a) Overall Test Accuracy Comparison")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(loc="lower right", frameon=True, fontsize=8.3)

    # Right: Per-class mean accuracy (Linear vs RBF)
    ax2 = axes[1]
    digits = per_class_df["digit"].values
    lin_cls = per_class_df["linear_mean_acc"].values * 100.0
    rbf_cls = per_class_df["rbf_mean_acc"].values * 100.0
    gains = rbf_cls - lin_cls

    x2 = np.arange(len(digits))
    w2 = 0.36
    ax2.bar(x2 - w2 / 2, lin_cls, w2, label="Linear SVM (Mean)", color="#2b7bba")
    ax2.bar(x2 + w2 / 2, rbf_cls, w2, label="RBF-SVM (Mean)", color="#d95f02")

    for i, g in enumerate(gains):
        top = max(lin_cls[i], rbf_cls[i])
        ax2.text(
            x2[i], top + 0.25, f"{g:+.1f}%",
            ha="center", va="bottom", fontsize=7.8,
            color="#006d2c" if g >= 0 else "#a50f15",
            fontweight="bold",
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([str(d) for d in digits])
    ax2.set_xlabel("Digit Class")
    ax2.set_ylabel("Mean Test Accuracy Across Trials (%)")
    ax2.set_ylim(75.0, 102.5)
    ax2.set_title("(b) Per-Class Accuracy & Nonlinear Kernel Gain")
    ax2.grid(True, axis="y", ls=":", alpha=0.45)
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig5_confusion_matrices(
    cm_lin_pooled: np.ndarray,
    cm_rbf_pooled: np.ndarray,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.7))
    diff = cm_rbf_pooled - cm_lin_pooled

    panels = [
        (cm_lin_pooled, "Linear SVM (Pooled N=4,000)", "Blues", 0, 400, False),
        (cm_rbf_pooled, "RBF-SVM (Pooled N=4,000)", "Blues", 0, 400, False),
        (diff, "Difference: RBF − Linear", "RdBu_r", -25, 25, True),
    ]

    for idx, (mat, title, cmap, vmin, vmax, is_diff) in enumerate(panels):
        ax = axes[idx]
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(10))
        ax.set_yticks(range(10))
        ax.set_xlabel("Predicted Label")
        if idx == 0:
            ax.set_ylabel("True Label")
        ax.set_title(title)

        for r in range(10):
            for c in range(10):
                val = int(mat[r, c])
                if is_diff:
                    if val == 0:
                        continue
                    txt = f"{val:+d}"
                    txt_color = "white" if abs(val) > 13 else "black"
                else:
                    if val == 0:
                        continue
                    txt = str(val)
                    txt_color = "white" if val > 210 else "black"
                ax.text(c, r, txt, ha="center", va="center", fontsize=7.3, color=txt_color)

        fig.colorbar(im, ax=ax, shrink=0.82, pad=0.03)

    fig.suptitle(
        "Pooled Confusion Matrices Across Both Trials (400 Test Images per Class)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_fig6_disagreement_samples(
    X_te_t1: np.ndarray,
    y_te_t1: np.ndarray,
    lin_pred_t1: np.ndarray,
    rbf_pred_t1: np.ndarray,
    idx_te_t1_1based: np.ndarray,
    out_path: Path,
) -> None:
    # Row 1: Linear wrong & RBF right (prefer diverse digit classes)
    mask_rbf_wins = (lin_pred_t1 != y_te_t1) & (rbf_pred_t1 == y_te_t1)
    win_indices = np.where(mask_rbf_wins)[0]
    selected_wins: List[int] = []
    seen_classes = set()
    for i in win_indices:
        cls = int(y_te_t1[i])
        if cls not in seen_classes:
            selected_wins.append(int(i))
            seen_classes.add(cls)
        if len(selected_wins) == 8:
            break
    if len(selected_wins) < 8:
        for i in win_indices:
            if int(i) not in selected_wins:
                selected_wins.append(int(i))
            if len(selected_wins) == 8:
                break

    # Row 2: RBF failures (mix of Linear-right/RBF-wrong first, then shared failures)
    mask_lin_wins = (lin_pred_t1 == y_te_t1) & (rbf_pred_t1 != y_te_t1)
    mask_both_fail = (lin_pred_t1 != y_te_t1) & (rbf_pred_t1 != y_te_t1)
    selected_fails: List[int] = []
    for i in np.where(mask_lin_wins)[0]:
        selected_fails.append(int(i))
        if len(selected_fails) == 4:
            break
    for i in np.where(mask_both_fail)[0]:
        if int(i) not in selected_fails:
            selected_fails.append(int(i))
        if len(selected_fails) == 8:
            break

    fig, axes = plt.subplots(2, 8, figsize=(13.6, 4.3))
    for col, sample_pos in enumerate(selected_wins):
        ax = axes[0, col]
        img = vec_to_image(X_te_t1[sample_pos])
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        t_lbl = int(y_te_t1[sample_pos])
        l_lbl = int(lin_pred_t1[sample_pos])
        r_lbl = int(rbf_pred_t1[sample_pos])
        sid = int(idx_te_t1_1based[sample_pos])
        ax.set_title(
            f"#{sid} True:{t_lbl}\nLin:{l_lbl} | RBF:{r_lbl}",
            fontsize=8.2, color="#006d2c",
        )

    for col, sample_pos in enumerate(selected_fails):
        ax = axes[1, col]
        img = vec_to_image(X_te_t1[sample_pos])
        ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        t_lbl = int(y_te_t1[sample_pos])
        l_lbl = int(lin_pred_t1[sample_pos])
        r_lbl = int(rbf_pred_t1[sample_pos])
        sid = int(idx_te_t1_1based[sample_pos])
        tag = "Lin OK" if l_lbl == t_lbl else "Both Err"
        ax.set_title(
            f"#{sid} True:{t_lbl} ({tag})\nLin:{l_lbl} | RBF:{r_lbl}",
            fontsize=8.0, color="#a50f15",
        )

    axes[0, 0].set_ylabel("RBF Fixes\nLinear Errors", fontsize=9.5, fontweight="bold", color="#006d2c")
    axes[1, 0].set_ylabel("Remaining\nRBF Errors", fontsize=9.5, fontweight="bold", color="#a50f15")

    fig.suptitle(
        "Representative Trial 1 Test Samples: Nonlinear RBF Corrections vs. Remaining Hard Errors",
        fontsize=12.0, fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Execution Pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    setup_plot_style()
    out_dir = DEFAULT_ROOT / "results" / "part_b"
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading digits4000 dataset (scaling pixels to [0, 1])...")
    X, y, trainset, testset, scaling_time = load_digits4000(scale_01=True)
    print(f"Loaded X={X.shape}, y={y.shape}, scaling_time={scaling_time:.6f}s")

    lin_cv_frames = []
    rbf_cv_frames = []
    ova_rows = []

    best_lin: Dict[int, Dict[str, Any]] = {}
    best_rbf: Dict[int, Dict[str, Any]] = {}

    lin_eval: Dict[int, Dict[str, Any]] = {}
    rbf_eval: Dict[int, Dict[str, Any]] = {}
    lin_cv_times: Dict[int, Dict[str, float]] = {}
    rbf_cv_times: Dict[int, Dict[str, float]] = {}

    trial_test_data: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for t_idx in (0, 1):
        t_num = t_idx + 1
        X_tr, y_tr, X_te, y_te, te_idx_1based = get_trial_split(X, y, trainset, testset, t_idx)
        trial_test_data[t_num] = (X_te, y_te, te_idx_1based)

        print(f"\n[Trial {t_num}] Running 3-fold CV for Linear SVM ({len(LINEAR_C_GRID)} configs)...")
        df_lin, b_lin, wall_lin, cum_lin = run_cv_grid(
            X_tr, y_tr, t_num, "linear", LINEAR_C_GRID, None, ova=False
        )
        lin_cv_frames.append(df_lin)
        best_lin[t_num] = b_lin
        lin_cv_times[t_num] = {"wall_sec": wall_lin, "single_core_equiv_sec": cum_lin}
        print(
            f"  Best Linear CV: C={b_lin['C']:g}, CV acc={b_lin['cv_acc_mean']:.4f} "
            f"(wall={wall_lin:.2f}s, single-core={cum_lin:.2f}s)"
        )

        lin_res = fit_and_evaluate_final(
            X_tr, y_tr, X_te, y_te, "linear", float(b_lin["C"]), None, ova=False
        )
        lin_eval[t_num] = lin_res
        print(
            f"  Final Linear Test Acc: {lin_res['test_acc']:.4f} "
            f"(errors={lin_res['n_errors']}/2000, SVs={lin_res['n_sv_total']}, "
            f"train={lin_res['train_time_mean_sec']:.4f}s, pred={lin_res['pred_time_mean_sec']:.4f}s)"
        )

        print(
            f"[Trial {t_num}] Running 3-fold CV for RBF-SVM "
            f"({len(RBF_C_GRID) * len(RBF_GAMMA_GRID)} configs)..."
        )
        df_rbf, b_rbf, wall_rbf, cum_rbf = run_cv_grid(
            X_tr, y_tr, t_num, "rbf", RBF_C_GRID, RBF_GAMMA_GRID, ova=False
        )
        rbf_cv_frames.append(df_rbf)
        best_rbf[t_num] = b_rbf
        rbf_cv_times[t_num] = {"wall_sec": wall_rbf, "single_core_equiv_sec": cum_rbf}
        print(
            f"  Best RBF CV: C={b_rbf['C']:g}, gamma={b_rbf['gamma']:g}, "
            f"CV acc={b_rbf['cv_acc_mean']:.4f} "
            f"(wall={wall_rbf:.2f}s, single-core={cum_rbf:.2f}s)"
        )

        rbf_res = fit_and_evaluate_final(
            X_tr, y_tr, X_te, y_te, "rbf", float(b_rbf["C"]), float(b_rbf["gamma"]), ova=False
        )
        rbf_eval[t_num] = rbf_res
        print(
            f"  Final RBF Test Acc: {rbf_res['test_acc']:.4f} "
            f"(errors={rbf_res['n_errors']}/2000, SVs={rbf_res['n_sv_total']}, "
            f"train={rbf_res['train_time_mean_sec']:.4f}s, pred={rbf_res['pred_time_mean_sec']:.4f}s)"
        )

        # Supplementary OvA Ablation
        print(f"[Trial {t_num}] Running supplementary OvA (1-vs-all) ablation...")
        _, b_ova_lin, wall_ol, cum_ol = run_cv_grid(
            X_tr, y_tr, t_num, "linear", OVA_LINEAR_C_GRID, None, ova=True
        )
        res_ova_lin = fit_and_evaluate_final(
            X_tr, y_tr, X_te, y_te, "linear", float(b_ova_lin["C"]), None, ova=True, repeats=3
        )
        ova_rows.append(
            {
                "trial": t_num,
                "kernel": "linear",
                "scheme": "OvA (10 binary SVMs)",
                "best_C": float(b_ova_lin["C"]),
                "best_gamma": np.nan,
                "cv_acc": float(b_ova_lin["cv_acc_mean"]),
                "test_acc": res_ova_lin["test_acc"],
                "n_sv_sum_across_classifiers": res_ova_lin["n_sv_total"],
                "train_time_sec": res_ova_lin["train_time_mean_sec"],
                "pred_time_sec": res_ova_lin["pred_time_mean_sec"],
                "cv_wall_sec": wall_ol,
                "cv_single_core_sec": cum_ol,
            }
        )

        _, b_ova_rbf, wall_or, cum_or = run_cv_grid(
            X_tr, y_tr, t_num, "rbf", OVA_RBF_C_GRID, OVA_RBF_GAMMA_GRID, ova=True
        )
        res_ova_rbf = fit_and_evaluate_final(
            X_tr, y_tr, X_te, y_te, "rbf", float(b_ova_rbf["C"]), float(b_ova_rbf["gamma"]), ova=True, repeats=3
        )
        ova_rows.append(
            {
                "trial": t_num,
                "kernel": "rbf",
                "scheme": "OvA (10 binary SVMs)",
                "best_C": float(b_ova_rbf["C"]),
                "best_gamma": float(b_ova_rbf["gamma"]),
                "cv_acc": float(b_ova_rbf["cv_acc_mean"]),
                "test_acc": res_ova_rbf["test_acc"],
                "n_sv_sum_across_classifiers": res_ova_rbf["n_sv_total"],
                "train_time_sec": res_ova_rbf["train_time_mean_sec"],
                "pred_time_sec": res_ova_rbf["pred_time_mean_sec"],
                "cv_wall_sec": wall_or,
                "cv_single_core_sec": cum_or,
            }
        )
        print(
            f"  OvA Linear Test={res_ova_lin['test_acc']:.4f} (C={b_ova_lin['C']:g}), "
            f"OvA RBF Test={res_ova_rbf['test_acc']:.4f} (C={b_ova_rbf['C']:g}, g={b_ova_rbf['gamma']:g})"
        )

    # Save CV CSVs
    print("\n[2/6] Saving CV tables, test predictions, and summary metrics...")
    lin_cv_all = pd.concat(lin_cv_frames, ignore_index=True)
    rbf_cv_all = pd.concat(rbf_cv_frames, ignore_index=True)
    lin_cv_all.to_csv(out_dir / "linear_svm_cv_results.csv", index=False)
    rbf_cv_all.to_csv(out_dir / "rbf_svm_cv_results.csv", index=False)

    ova_df = pd.DataFrame(ova_rows)
    ova_df.to_csv(out_dir / "ova_ablation_results.csv", index=False)

    # Save Trial 1 & Trial 2 predictions for Member A
    for t_num in (1, 2):
        _, y_te, te_idx_1based = trial_test_data[t_num]
        l_pred = lin_eval[t_num]["y_pred"]
        r_pred = rbf_eval[t_num]["y_pred"]
        pred_df = pd.DataFrame(
            {
                "sample_idx_1based": te_idx_1based,
                "true_label": y_te,
                "linear_svm_pred": l_pred,
                "rbf_svm_pred": r_pred,
                "linear_correct": (l_pred == y_te).astype(int),
                "rbf_correct": (r_pred == y_te).astype(int),
                "disagreement": (l_pred != r_pred).astype(int),
            }
        )
        pred_df.to_csv(out_dir / f"test_predictions_trial{t_num}.csv", index=False)

    # Per-class accuracy table
    per_class_rows = []
    for d in range(10):
        l1 = lin_eval[1]["per_class_acc"][d]
        l2 = lin_eval[2]["per_class_acc"][d]
        r1 = rbf_eval[1]["per_class_acc"][d]
        r2 = rbf_eval[2]["per_class_acc"][d]
        lm = 0.5 * (l1 + l2)
        rm = 0.5 * (r1 + r2)
        per_class_rows.append(
            {
                "digit": d,
                "linear_trial1_acc": l1,
                "linear_trial2_acc": l2,
                "linear_mean_acc": lm,
                "rbf_trial1_acc": r1,
                "rbf_trial2_acc": r2,
                "rbf_mean_acc": rm,
                "rbf_minus_linear_acc": rm - lm,
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_df.to_csv(out_dir / "per_class_accuracy.csv", index=False)

    # Pooled confusion matrices & top error reductions
    cm_lin_pooled = np.array(lin_eval[1]["confusion_matrix"]) + np.array(lin_eval[2]["confusion_matrix"])
    cm_rbf_pooled = np.array(rbf_eval[1]["confusion_matrix"]) + np.array(rbf_eval[2]["confusion_matrix"])

    conf_pairs = []
    for true_d in range(10):
        for pred_d in range(10):
            if true_d == pred_d:
                continue
            lin_cnt = int(cm_lin_pooled[true_d, pred_d])
            rbf_cnt = int(cm_rbf_pooled[true_d, pred_d])
            if lin_cnt > 0 or rbf_cnt > 0:
                conf_pairs.append(
                    {
                        "true_digit": true_d,
                        "pred_digit": pred_d,
                        "linear_errors": lin_cnt,
                        "rbf_errors": rbf_cnt,
                        "error_reduction": lin_cnt - rbf_cnt,
                    }
                )
    conf_pairs_sorted = sorted(conf_pairs, key=lambda x: (-x["linear_errors"], -x["error_reduction"]))

    # McNemar significance tests
    mcnemar_t1 = mcnemar_stats(
        trial_test_data[1][1], lin_eval[1]["y_pred"], rbf_eval[1]["y_pred"]
    )
    mcnemar_t2 = mcnemar_stats(
        trial_test_data[2][1], lin_eval[2]["y_pred"], rbf_eval[2]["y_pred"]
    )
    y_pooled = np.concatenate([trial_test_data[1][1], trial_test_data[2][1]])
    lin_pooled = np.concatenate([lin_eval[1]["y_pred"], lin_eval[2]["y_pred"]])
    rbf_pooled = np.concatenate([rbf_eval[1]["y_pred"], rbf_eval[2]["y_pred"]])
    mcnemar_pooled = mcnemar_stats(y_pooled, lin_pooled, rbf_pooled)

    # Cross-trial aggregates
    lin_accs = [lin_eval[1]["test_acc"], lin_eval[2]["test_acc"]]
    rbf_accs = [rbf_eval[1]["test_acc"], rbf_eval[2]["test_acc"]]
    lin_mean = float(np.mean(lin_accs))
    lin_std = float(np.std(lin_accs, ddof=1))
    rbf_mean = float(np.mean(rbf_accs))
    rbf_std = float(np.std(rbf_accs, ddof=1))

    lin_err_mean = 1.0 - lin_mean
    rbf_err_mean = 1.0 - rbf_mean
    rel_err_reduction = (lin_err_mean - rbf_err_mean) / lin_err_mean
    knn_err_mean = 1.0 - PA3_1NN_BASELINE["mean"]
    rel_err_red_vs_knn = (knn_err_mean - rbf_err_mean) / knn_err_mean

    def _strip_ypred(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "y_pred"}

    summary: Dict[str, Any] = {
        "metadata": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "random_state": RANDOM_STATE,
            "cv_folds": N_SPLITS,
            "timing_repeats": N_TIMING_REPEATS,
            "pixel_scaling": "[0, 1] via X / 255.0",
            "scaling_time_sec": scaling_time,
        },
        "reference_1nn_baseline": PA3_1NN_BASELINE,
        "linear_svm_ovo": {
            "trial_1": {
                "best_C": float(best_lin[1]["C"]),
                "best_cv_acc": float(best_lin[1]["cv_acc_mean"]),
                "best_cv_std": float(best_lin[1]["cv_acc_std"]),
                "cv_wall_time_sec": lin_cv_times[1]["wall_sec"],
                "cv_single_core_time_sec": lin_cv_times[1]["single_core_equiv_sec"],
                **_strip_ypred(lin_eval[1]),
            },
            "trial_2": {
                "best_C": float(best_lin[2]["C"]),
                "best_cv_acc": float(best_lin[2]["cv_acc_mean"]),
                "best_cv_std": float(best_lin[2]["cv_acc_std"]),
                "cv_wall_time_sec": lin_cv_times[2]["wall_sec"],
                "cv_single_core_time_sec": lin_cv_times[2]["single_core_equiv_sec"],
                **_strip_ypred(lin_eval[2]),
            },
            "mean_test_acc": lin_mean,
            "std_test_acc_ddof1": lin_std,
            "mean_train_time_sec": float(
                0.5 * (lin_eval[1]["train_time_mean_sec"] + lin_eval[2]["train_time_mean_sec"])
            ),
            "mean_pred_time_sec": float(
                0.5 * (lin_eval[1]["pred_time_mean_sec"] + lin_eval[2]["pred_time_mean_sec"])
            ),
            "mean_n_sv": float(0.5 * (lin_eval[1]["n_sv_total"] + lin_eval[2]["n_sv_total"])),
            "mean_sv_pct": float(0.5 * (lin_eval[1]["sv_pct_of_train"] + lin_eval[2]["sv_pct_of_train"])),
        },
        "rbf_svm_ovo": {
            "trial_1": {
                "best_C": float(best_rbf[1]["C"]),
                "best_gamma": float(best_rbf[1]["gamma"]),
                "best_cv_acc": float(best_rbf[1]["cv_acc_mean"]),
                "best_cv_std": float(best_rbf[1]["cv_acc_std"]),
                "cv_wall_time_sec": rbf_cv_times[1]["wall_sec"],
                "cv_single_core_time_sec": rbf_cv_times[1]["single_core_equiv_sec"],
                **_strip_ypred(rbf_eval[1]),
            },
            "trial_2": {
                "best_C": float(best_rbf[2]["C"]),
                "best_gamma": float(best_rbf[2]["gamma"]),
                "best_cv_acc": float(best_rbf[2]["cv_acc_mean"]),
                "best_cv_std": float(best_rbf[2]["cv_acc_std"]),
                "cv_wall_time_sec": rbf_cv_times[2]["wall_sec"],
                "cv_single_core_time_sec": rbf_cv_times[2]["single_core_equiv_sec"],
                **_strip_ypred(rbf_eval[2]),
            },
            "mean_test_acc": rbf_mean,
            "std_test_acc_ddof1": rbf_std,
            "mean_train_time_sec": float(
                0.5 * (rbf_eval[1]["train_time_mean_sec"] + rbf_eval[2]["train_time_mean_sec"])
            ),
            "mean_pred_time_sec": float(
                0.5 * (rbf_eval[1]["pred_time_mean_sec"] + rbf_eval[2]["pred_time_mean_sec"])
            ),
            "mean_n_sv": float(0.5 * (rbf_eval[1]["n_sv_total"] + rbf_eval[2]["n_sv_total"])),
            "mean_sv_pct": float(0.5 * (rbf_eval[1]["sv_pct_of_train"] + rbf_eval[2]["sv_pct_of_train"])),
        },
        "comparisons": {
            "rbf_minus_linear_trial1": float(rbf_accs[0] - lin_accs[0]),
            "rbf_minus_linear_trial2": float(rbf_accs[1] - lin_accs[1]),
            "rbf_minus_linear_mean": float(rbf_mean - lin_mean),
            "rbf_relative_error_reduction_vs_linear": float(rel_err_reduction),
            "rbf_minus_1nn_trial1": float(rbf_accs[0] - PA3_1NN_BASELINE["trial_1"]),
            "rbf_minus_1nn_trial2": float(rbf_accs[1] - PA3_1NN_BASELINE["trial_2"]),
            "rbf_minus_1nn_mean": float(rbf_mean - PA3_1NN_BASELINE["mean"]),
            "rbf_relative_error_reduction_vs_1nn": float(rel_err_red_vs_knn),
            "linear_minus_1nn_mean": float(lin_mean - PA3_1NN_BASELINE["mean"]),
            "mcnemar_trial_1": mcnemar_t1,
            "mcnemar_trial_2": mcnemar_t2,
            "mcnemar_pooled": mcnemar_pooled,
            "top_confused_pairs_linear_vs_rbf": conf_pairs_sorted[:12],
        },
        "ova_ablation": ova_rows,
    }

    with open(out_dir / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Clean summary table CSV
    summary_table = pd.DataFrame(
        [
            {
                "Model": "1-NN Baseline (Euclidean, PA-3)",
                "Feature_Dim": 784,
                "Trial1_Acc": PA3_1NN_BASELINE["trial_1"],
                "Trial2_Acc": PA3_1NN_BASELINE["trial_2"],
                "Mean_Acc": PA3_1NN_BASELINE["mean"],
                "Std_Acc": PA3_1NN_BASELINE["std_reported_in_pdf"],
                "Best_Params_T1": "k=1",
                "Best_Params_T2": "k=1",
                "Mean_SVs": np.nan,
                "Mean_Train_Time_s": np.nan,
                "Mean_Pred_Time_s": np.nan,
            },
            {
                "Model": "Linear SVM (LIBSVM OvO)",
                "Feature_Dim": 784,
                "Trial1_Acc": lin_accs[0],
                "Trial2_Acc": lin_accs[1],
                "Mean_Acc": lin_mean,
                "Std_Acc": lin_std,
                "Best_Params_T1": f"C={best_lin[1]['C']:g}",
                "Best_Params_T2": f"C={best_lin[2]['C']:g}",
                "Mean_SVs": summary["linear_svm_ovo"]["mean_n_sv"],
                "Mean_Train_Time_s": summary["linear_svm_ovo"]["mean_train_time_sec"],
                "Mean_Pred_Time_s": summary["linear_svm_ovo"]["mean_pred_time_sec"],
            },
            {
                "Model": "RBF-SVM (LIBSVM OvO)",
                "Feature_Dim": 784,
                "Trial1_Acc": rbf_accs[0],
                "Trial2_Acc": rbf_accs[1],
                "Mean_Acc": rbf_mean,
                "Std_Acc": rbf_std,
                "Best_Params_T1": f"C={best_rbf[1]['C']:g}, gamma={best_rbf[1]['gamma']:g}",
                "Best_Params_T2": f"C={best_rbf[2]['C']:g}, gamma={best_rbf[2]['gamma']:g}",
                "Mean_SVs": summary["rbf_svm_ovo"]["mean_n_sv"],
                "Mean_Train_Time_s": summary["rbf_svm_ovo"]["mean_train_time_sec"],
                "Mean_Pred_Time_s": summary["rbf_svm_ovo"]["mean_pred_time_sec"],
            },
        ]
    )
    summary_table.to_csv(out_dir / "summary_table.csv", index=False)

    # Reference JSON for Member C (784-dim PCA reference point)
    ref_for_c = {
        "description": "784-dim unreduced RBF-SVM reference metrics for Member C's PCA comparison plot",
        "feature_dim": 784,
        "pixel_scaling": "[0, 1] (X / 255.0)",
        "scaling_time_sec": scaling_time,
        "trial_1": {
            "best_C": float(best_rbf[1]["C"]),
            "best_gamma": float(best_rbf[1]["gamma"]),
            "cv_acc_mean": float(best_rbf[1]["cv_acc_mean"]),
            "test_acc": float(rbf_eval[1]["test_acc"]),
            "n_sv_total": int(rbf_eval[1]["n_sv_total"]),
            "train_time_mean_sec": float(rbf_eval[1]["train_time_mean_sec"]),
            "pred_time_mean_sec": float(rbf_eval[1]["pred_time_mean_sec"]),
            "cv_wall_time_sec": float(rbf_cv_times[1]["wall_sec"]),
            "cv_single_core_time_sec": float(rbf_cv_times[1]["single_core_equiv_sec"]),
        },
        "trial_2": {
            "best_C": float(best_rbf[2]["C"]),
            "best_gamma": float(best_rbf[2]["gamma"]),
            "cv_acc_mean": float(best_rbf[2]["cv_acc_mean"]),
            "test_acc": float(rbf_eval[2]["test_acc"]),
            "n_sv_total": int(rbf_eval[2]["n_sv_total"]),
            "train_time_mean_sec": float(rbf_eval[2]["train_time_mean_sec"]),
            "pred_time_mean_sec": float(rbf_eval[2]["pred_time_mean_sec"]),
            "cv_wall_time_sec": float(rbf_cv_times[2]["wall_sec"]),
            "cv_single_core_time_sec": float(rbf_cv_times[2]["single_core_equiv_sec"]),
        },
        "mean_test_acc": rbf_mean,
        "std_test_acc_ddof1": rbf_std,
        "mean_train_time_sec": summary["rbf_svm_ovo"]["mean_train_time_sec"],
        "mean_pred_time_sec": summary["rbf_svm_ovo"]["mean_pred_time_sec"],
        "mean_n_sv": summary["rbf_svm_ovo"]["mean_n_sv"],
        "timing_note": "Timings measured on Member B's CPU; Member C can re-run part_b_svm_kernels.py on C's machine if strict same-hardware timing is needed.",
    }
    with open(out_dir / "rbf_784_reference_for_C.json", "w", encoding="utf-8") as f:
        json.dump(ref_for_c, f, indent=2)

    # Generate all 6 figures
    print("[3/6] Generating Fig 1 (Linear SVM CV curve & SV ratio)...")
    plot_fig1_linear_cv(lin_cv_all, best_lin, fig_dir / "fig1_linear_svm_cv_curve.png")

    print("[4/6] Generating Fig 2 & Fig 3 (RBF-SVM CV heatmaps & parameter slices)...")
    plot_fig2_rbf_heatmaps(rbf_cv_all, best_rbf, fig_dir / "fig2_rbf_svm_cv_heatmaps.png")
    plot_fig3_rbf_slices(rbf_cv_all, best_rbf, best_lin, fig_dir / "fig3_rbf_svm_param_slices.png")

    print("[5/6] Generating Fig 4 & Fig 5 (Overall/per-class comparison & confusion matrices)...")
    plot_fig4_comparison_per_class(summary, per_class_df, fig_dir / "fig4_kernel_comparison_per_class.png")
    plot_fig5_confusion_matrices(cm_lin_pooled, cm_rbf_pooled, fig_dir / "fig5_confusion_matrices.png")

    print("[6/6] Generating Fig 6 (Representative disagreement & error digit montage)...")
    X_te_t1, y_te_t1, idx_te_t1 = trial_test_data[1]
    plot_fig6_disagreement_samples(
        X_te_t1,
        y_te_t1,
        lin_eval[1]["y_pred"],
        rbf_eval[1]["y_pred"],
        idx_te_t1,
        fig_dir / "fig6_disagreement_samples.png",
    )

    print("\n=== DONE! Summary ===")
    print(f"Linear SVM OvO : T1={lin_accs[0]:.4f}, T2={lin_accs[1]:.4f}, Mean={lin_mean:.4f} (std={lin_std:.4f})")
    print(f"RBF-SVM OvO    : T1={rbf_accs[0]:.4f}, T2={rbf_accs[1]:.4f}, Mean={rbf_mean:.4f} (std={rbf_std:.4f})")
    print(f"Nonlinear Gain : +{rbf_mean - lin_mean:.4f} (+{(rbf_mean - lin_mean)*100:.2f} pp) over Linear SVM; "
          f"+{rbf_mean - PA3_1NN_BASELINE['mean']:.4f} (+{(rbf_mean - PA3_1NN_BASELINE['mean'])*100:.2f} pp) over 1-NN")
    print(f"McNemar Pooled : b(Lin err/RBF ok)={mcnemar_pooled['linear_wrong_rbf_right']}, "
          f"c(Lin ok/RBF err)={mcnemar_pooled['linear_right_rbf_wrong']}, p={mcnemar_pooled['exact_two_sided_p']:.3e}")


if __name__ == "__main__":
    main()
