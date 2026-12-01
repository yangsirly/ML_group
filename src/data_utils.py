"""Shared dataset loading and image utilities for CS5487 Digit Classification."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.io


DEFAULT_ROOT = Path(__file__).resolve().parent.parent


def load_digits4000(
    root_dir: str | Path | None = None,
    scale_01: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Load the digits4000 dataset from data/digits4000.mat or digits4000.zip.

    Parameters
    ----------
    root_dir : str | Path | None
        Project root directory containing ``digits4000.zip`` or ``data/digits4000.mat``.
        Defaults to the parent of ``src/``.
    scale_01 : bool
        If True, divide pixel values by 255.0 so features lie in [0, 1].

    Returns
    -------
    X : np.ndarray, shape (4000, 784), float64
        Row-wise feature matrix.
    y : np.ndarray, shape (4000,), int64
        Class labels in {0, ..., 9}.
    trainset : np.ndarray, shape (2, 2000), int64
        0-based training sample indices for Trial 1 (row 0) and Trial 2 (row 1).
    testset : np.ndarray, shape (2, 2000), int64
        0-based test sample indices for Trial 1 (row 0) and Trial 2 (row 1).
    scaling_time_sec : float
        Wall-clock time spent scaling pixel values to [0, 1] (0.0 if scale_01=False).
    """
    root = Path(root_dir) if root_dir is not None else DEFAULT_ROOT
    mat_path = root / "data" / "digits4000.mat"
    zip_path = root / "digits4000.zip"

    if mat_path.exists():
        mat = scipy.io.loadmat(mat_path)
    elif zip_path.exists():
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open("digits4000.mat") as member:
                mat = scipy.io.loadmat(io.BytesIO(member.read()))
    else:
        raise FileNotFoundError(
            f"Could not find {mat_path} or {zip_path}. "
            "Place digits4000.zip in the project root."
        )

    X_raw = mat["digits_vec"].T.astype(np.float64)
    y = mat["digits_labels"].ravel().astype(np.int64)
    trainset = mat["trainset"].astype(np.int64) - 1
    testset = mat["testset"].astype(np.int64) - 1

    if scale_01:
        t0 = time.perf_counter()
        X = X_raw / 255.0
        scaling_time_sec = time.perf_counter() - t0
    else:
        X = X_raw
        scaling_time_sec = 0.0

    return X, y, trainset, testset, float(scaling_time_sec)


def get_trial_split(
    X: np.ndarray,
    y: np.ndarray,
    trainset: np.ndarray,
    testset: np.ndarray,
    trial_idx: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return train/test features, labels, and 1-based test indices for a trial.

    Parameters
    ----------
    trial_idx : int
        0 for Trial 1, 1 for Trial 2.
    """
    if trial_idx not in (0, 1):
        raise ValueError(f"trial_idx must be 0 or 1, got {trial_idx}")

    tr_idx = trainset[trial_idx]
    te_idx = testset[trial_idx]
    return X[tr_idx], y[tr_idx], X[te_idx], y[te_idx], (te_idx + 1)


def vec_to_image(vec: np.ndarray) -> np.ndarray:
    """Reshape a 784-dim feature vector to a 28x28 upright image (MATLAB column-major order)."""
    return np.asarray(vec).reshape((28, 28), order="F")
