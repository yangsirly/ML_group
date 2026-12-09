"""Evaluate the course 1-NN baseline and combine the group's test results."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.metrics import confusion_matrix

from data_utils import DEFAULT_ROOT, get_trial_split, load_digits4000, vec_to_image


TRIALS = (1, 2)
DIGITS = np.arange(10)
COURSE_ACCURACY = {1: 0.9135, 2: 0.9185}
COURSE_MEAN = 0.9160
COURSE_STD = 0.0035
SOURCE_B_MODELS = {
    "svm_linear": ("linear_svm_ovo", "linear_svm_pred"),
    "svm_rbf": ("rbf_svm_ovo", "rbf_svm_pred"),
}
MODEL_NAMES = {
    "knn1": "1-NN (local run)",
    "svm_linear": "Linear SVM",
    "svm_rbf": "RBF-SVM",
    "pca_svm_rbf": "PCA + RBF-SVM",
}
SHORT_NAMES = {"knn1": "NN", "svm_linear": "Lin", "svm_rbf": "RBF", "pca_svm_rbf": "PCA"}
CONFIG_FIELDS = ["trial", "model", "dim"]
RESULT_FIELDS = CONFIG_FIELDS + [
    "C", "gamma", "selected", "test_acc", "feature_s", "train_s", "predict_s", "search_s",
]
PREDICTION_FIELDS = CONFIG_FIELDS + ["sample_id", "y_pred"]
CASES = {
    "rbf_corrects_knn": "RBF corrects 1-NN",
    "knn_correct_rbf_wrong": "1-NN correct, RBF wrong",
    "all_wrong": "All models wrong",
}


def nearest_indices(X_train: np.ndarray, X_test: np.ndarray) -> np.ndarray:
    """Find the first minimum in the prescribed training order for each query."""
    return np.concatenate([
        cdist(batch, X_train, metric="sqeuclidean").argmin(axis=1)
        for batch in np.array_split(X_test, (len(X_test) + 255) // 256)
    ])


def run_baseline(X, y, trainset, testset):
    runs, predictions, samples = [], [], []
    for trial in TRIALS:
        t = trial - 1
        X_train, y_train, X_test, y_test, ids = get_trial_split(
            X, y, trainset, testset, t
        )
        start = time.perf_counter()
        nearest = nearest_indices(X_train, X_test)
        y_pred = y_train[nearest]
        elapsed = time.perf_counter() - start
        key = {"trial": trial, "model": "knn1", "dim": X.shape[1]}
        runs.append({
            **key, "C": None, "gamma": None, "selected": 1,
            "test_acc": float(np.mean(y_test == y_pred)), "feature_s": 0,
            "train_s": 0, "predict_s": elapsed, "search_s": 0,
        })
        predictions.append(pd.DataFrame({**key, "sample_id": ids, "y_pred": y_pred}))
        samples.append(pd.DataFrame({
            "trial": trial, "sample_id": ids, "true_label": y_test,
            "nearest_train_id": trainset[t, nearest] + 1,
        }))
    return pd.DataFrame(runs), pd.concat(predictions), pd.concat(samples)


def read_part_b(directory: Path):
    summary = json.loads((directory / "summary_metrics.json").read_text(encoding="utf-8"))
    runs, predictions = [], []
    for trial in TRIALS:
        data = pd.read_csv(directory / f"test_predictions_trial{trial}.csv")
        for model, (result_key, column) in SOURCE_B_MODELS.items():
            metrics = summary[result_key][f"trial_{trial}"]
            key = {"trial": trial, "model": model, "dim": 784}
            runs.append({
                **key, "C": metrics["best_C"], "gamma": metrics.get("best_gamma"),
                "selected": 1, "test_acc": metrics["test_acc"], "feature_s": 0,
                "train_s": metrics["train_time_mean_sec"],
                "predict_s": metrics["pred_time_mean_sec"],
                "search_s": metrics["cv_wall_time_sec"],
            })
            predictions.append(pd.DataFrame({
                **key, "sample_id": data["sample_idx_1based"], "y_pred": data[column],
            }))
    return pd.DataFrame(runs), pd.concat(predictions)


def read_part_c(directory: Path):
    runs = pd.read_csv(directory / "results.csv").loc[:, RESULT_FIELDS]
    predictions = pd.read_csv(directory / "predictions.csv").loc[:, PREDICTION_FIELDS]
    expected = {(t, "pca_svm_rbf", d) for t in TRIALS for d in (30, 60, 100, 150)}
    run_keys = set(runs[CONFIG_FIELDS].itertuples(index=False, name=None))
    prediction_keys = set(predictions[CONFIG_FIELDS].itertuples(index=False, name=None))
    if len(runs) != len(expected) or run_keys != expected or prediction_keys != expected:
        raise ValueError("Part C must supply each trial and PCA dimension (30, 60, 100, 150).")
    selected_counts = runs.groupby("trial")["selected"].sum()
    if not runs["selected"].isin([0, 1]).all() or not selected_counts.eq(1).all():
        raise ValueError("Part C must mark exactly one configuration selected in each trial.")
    return runs, predictions


def align_selected(samples, runs, predictions):
    """Match configurations and sample IDs, independently of input row order."""
    aligned = samples.copy()
    chosen = runs.loc[runs["selected"].eq(1), CONFIG_FIELDS]
    for model, configs in chosen.groupby("model", sort=False):
        if sorted(configs["trial"]) != list(TRIALS):
            raise ValueError(f"{model} must have one selected configuration per trial.")
        matching = configs.merge(predictions, on=CONFIG_FIELDS, validate="one_to_many")
        aligned = aligned.merge(
            matching[["trial", "sample_id", "y_pred"]].rename(columns={"y_pred": model}),
            on=["trial", "sample_id"], how="left", validate="one_to_one",
        )
        if len(matching) != len(samples) or not aligned[model].isin(DIGITS).all():
            raise ValueError(f"{model} predictions must cover the prescribed test IDs and labels.")
    return aligned


def build_comparison(runs):
    rows = [{
        "model": "knn1_course", "trial1_dim": 784, "trial2_dim": 784,
        "trial1_acc": COURSE_ACCURACY[1], "trial2_acc": COURSE_ACCURACY[2],
        "mean_acc": COURSE_MEAN, "sample_std": COURSE_STD, "delta_vs_course_pp": 0.0,
        "source": "CS5487 PA-3, section 2",
    }]
    selected = runs[runs["selected"].eq(1)]
    for model, data in selected.groupby("model", sort=False):
        if model == "knn1":
            continue
        first, second = data.set_index("trial").loc[list(TRIALS)].itertuples()
        mean_acc = round(mean([first.test_acc, second.test_acc]), 10)
        rows.append({
            "model": model, "trial1_dim": first.dim, "trial2_dim": second.dim,
            "trial1_acc": first.test_acc, "trial2_acc": second.test_acc,
            "mean_acc": mean_acc, "sample_std": abs(first.test_acc - second.test_acc) / np.sqrt(2),
            "delta_vs_course_pp": round((mean_acc - COURSE_MEAN) * 100, 10),
            "source": "Member C" if model == "pca_svm_rbf" else "Member B (OvO)",
        })
    return pd.DataFrame(rows)


def confusion_outputs(aligned, models):
    rows = []
    pooled = {}
    groups = [(str(t), aligned.loc[aligned["trial"].eq(t)]) for t in TRIALS]
    for scope, data in [*groups, ("pooled", aligned)]:
        for model in models:
            matrix = confusion_matrix(data["true_label"], data[model], labels=DIGITS)
            if scope == "pooled":
                pooled[model] = matrix
            rows.extend(
                (scope, model, actual, predicted, matrix[actual, predicted])
                for actual in DIGITS for predicted in DIGITS
            )
    counts = pd.DataFrame(rows, columns=["trial", "model", "true_label", "pred_label", "count"])
    pairs = counts.loc[counts["true_label"].ne(counts["pred_label"]) & counts["count"].gt(0)]
    pairs = pairs.sort_values(
        ["trial", "model", "count", "true_label", "pred_label"],
        ascending=[True, True, False, True, True],
    )
    return counts, pairs, pooled


def select_examples(aligned, models):
    correct = aligned[models].eq(aligned["true_label"], axis=0)
    masks = {
        "rbf_corrects_knn": ~correct["knn1"] & correct["svm_rbf"],
        "knn_correct_rbf_wrong": correct["knn1"] & ~correct["svm_rbf"],
        "all_wrong": ~correct.any(axis=1),
    }
    items = []
    for name, mask in masks.items():
        candidates = aligned.loc[mask].copy()
        candidates["frequency"] = candidates.groupby(
            ["trial", "true_label", "knn1", "svm_rbf"]
        )["sample_id"].transform("size")
        winners = candidates.sort_values(
            ["frequency", "sample_id"], ascending=[False, True],
        ).drop_duplicates("trial")
        items.append(winners.drop(columns="frequency").assign(case=name))
    return pd.concat(items, ignore_index=True).loc[
        :, ["case", "trial", "sample_id", "true_label", "nearest_train_id", *models]
    ]


def plot_confusion(pooled, path):
    fig, axes = plt.subplots(
        1, len(pooled), figsize=(2.65 * len(pooled), 3.0), layout="constrained",
    )
    off_diagonal = ~np.eye(len(DIGITS), dtype=bool)
    max_error = max(1, max(matrix[off_diagonal].max() for matrix in pooled.values()))
    for ax, (model, matrix) in zip(np.atleast_1d(axes), pooled.items()):
        errors = np.where(off_diagonal, matrix, 0)
        ax.imshow(errors, cmap="Blues", vmin=0, vmax=max_error)
        for actual, predicted in np.argwhere(matrix > 0):
            on_diagonal = actual == predicted
            if on_diagonal:
                ax.add_patch(plt.Rectangle(
                    (predicted - 0.5, actual - 0.5), 1, 1, color="#e2e8f0", lw=0,
                ))
            dark_cell = not on_diagonal and errors[actual, predicted] > max_error * 0.60
            ax.text(predicted, actual, str(matrix[actual, predicted]),
                    ha="center", va="center", fontsize=7, color="white" if dark_cell else "#172033")
        ax.set(
            title=MODEL_NAMES[model], xlabel="Predicted digit", ylabel="True digit",
            xticks=DIGITS, yticks=DIGITS,
        )
        ax.tick_params(length=0, labelsize=8)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_examples(examples, X, models, path):
    fig = plt.figure(figsize=(8.2, 4.5), layout="constrained")
    grid = fig.add_gridspec(len(TRIALS), len(CASES))
    for row, trial in enumerate(TRIALS):
        for col, (case, title) in enumerate(CASES.items()):
            subgrid = grid[row, col].subgridspec(1, 2)
            axes = [fig.add_subplot(subgrid[0, i]) for i in range(2)]
            for ax in axes:
                ax.set_axis_off()
            selected = examples.loc[(examples["trial"] == trial) & (examples["case"] == case)]
            if selected.empty:
                axes[0].text(0.5, 0.5, "No example", ha="center", va="center")
                continue
            sample = selected.iloc[0]
            for ax, key in zip(axes, ["sample_id", "nearest_train_id"]):
                ax.imshow(vec_to_image(X[sample[key] - 1]), cmap="gray_r", vmin=0, vmax=1)
            preds = "  ".join(f"{SHORT_NAMES[m]} {sample[m]}" for m in models)
            axes[0].set_title(f"{title}\nTrial {trial}  ID {sample.sample_id}\nTrue {sample.true_label}",
                              loc="left", fontsize=9, linespacing=1.25)
            axes[1].set_title(f"Nearest train\nID {sample.nearest_train_id}", fontsize=8)
            axes[0].text(0, -0.1, preds, transform=axes[0].transAxes, fontsize=8, clip_on=False)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part-c-dir", type=Path, help="Directory containing Part C CSVs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT / "results" / "A")
    args = parser.parse_args()

    X, y, trainset, testset, _ = load_digits4000()
    a_runs, a_predictions, samples = run_baseline(X, y, trainset, testset)
    b_runs, b_predictions = read_part_b(DEFAULT_ROOT / "results" / "part_b")
    sources = [
        (a_runs, a_predictions, f"Member A local run ({platform.machine()})"),
        (b_runs, b_predictions, "Member B workstation"),
    ]
    if args.part_c_dir:
        c_runs, c_predictions = read_part_c(args.part_c_dir)
        sources.append((c_runs, c_predictions, "Member C run"))
    runs = pd.concat([
        r.astype({"C": "Float64", "gamma": "Float64"}).assign(timing_source=source)
        for r, _, source in sources
    ], ignore_index=True)
    predictions = pd.concat([p for _, p, _ in sources], ignore_index=True)
    aligned = align_selected(samples, runs, predictions)
    models = [model for model in MODEL_NAMES if model in aligned]
    counts, pairs, pooled = confusion_outputs(aligned, models)
    examples = select_examples(aligned, models)
    tables = {
        "results": a_runs[RESULT_FIELDS],
        "predictions": a_predictions[PREDICTION_FIELDS],
        "model_runs": runs,
        "comparison": build_comparison(runs),
        "confusion_matrices": counts,
        "confusion_pairs": pairs,
        "representative_samples": examples,
    }

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".part_a_", dir=args.output_dir.parent) as staging_dir:
        staging = Path(staging_dir)
        for name, table in tables.items():
            table.to_csv(staging / f"{name}.csv", index=False, lineterminator="\n")
        plot_confusion(pooled, staging / "confusion_matrices.png")
        plot_examples(examples, X, models, staging / "representative_samples.png")
        args.output_dir.mkdir(exist_ok=True)
        for artifact in staging.iterdir():
            artifact.replace(args.output_dir / artifact.name)

    for result in a_runs.itertuples():
        print(f"Trial {result.trial}: local 1-NN {result.test_acc:.2%}, "
              f"course reference {COURSE_ACCURACY[result.trial]:.2%}")
    print(f"Wrote Member A results to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
