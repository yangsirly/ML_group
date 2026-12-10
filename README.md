# CS5487 Course Project — Handwritten Digit Classification (`digits4000`)

Consolidated repository for the CS5487 group project investigating feature representations (784-dim raw pixels vs. PCA) and classifier complexity (1-NN, Linear SVM, RBF-SVM).

## Project Structure

```text
ML_group/
├── README.md                          # Project overview and usage guide
├── requirements.txt                   # Python dependencies
├── digits4000.zip                     # Course-provided MNIST subset (4,000 x 784)
├── digits4000_txt.zip                 # Text export of digits4000
├── CS5487_Project_Proposal.docx       # Approved project proposal
├── PA-3-courseproject.pdf             # Assignment specification
├── src/
│   ├── data_utils.py                  # Shared data loader & column-major image helper (for A, B, C)
│   ├── part_a_baseline_eval.py        # Member A: 1-NN baseline and cross-model evaluation
│   ├── part_b_svm_kernels.py          # Member B: 784-dim Linear SVM vs RBF-SVM experiments & plots
│   ├── build_part_b_docx.py           # Generates Word report section for Member B
│   ├── part_c_pca_rbf.py              # Member C: PCA (30/60/100/150) + RBF-SVM experiments & plots
│   └── build_part_c_docx.py           # Generates Word report section for Member C
├── results/
│   ├── A/                             # 1-NN results, 4-model comparisons, and error analysis
│   ├── part_b/                        # Member B CSV/JSON outputs & 300-DPI figures
│   │   ├── summary_metrics.json
│   │   ├── summary_table.csv
│   │   ├── linear_svm_cv_results.csv
│   │   ├── rbf_svm_cv_results.csv
│   │   ├── ova_ablation_results.csv
│   │   ├── per_class_accuracy.csv
│   │   ├── test_predictions_trial1.csv
│   │   ├── test_predictions_trial2.csv
│   │   ├── rbf_784_reference_for_C.json
│   │   └── figures/
│   └── part_c/                        # Member C PCA CSV/JSON outputs & 300-DPI figures
│       ├── results.csv                # Standardized exchange table for Part A integration
│       ├── predictions.csv            # Per-sample predictions across dims 30/60/100/150
│       ├── pca_summary_table.csv      # Complete comparison (30/60/100/150 + 784 ref)
│       ├── pca_rbf_cv_results.csv
│       ├── pca_explained_variance.csv
│       ├── per_class_accuracy.csv
│       ├── summary_metrics.json
│       └── figures/
└── docs/
    ├── Part_B_Report_Section_EN.md    # English report section (Member B)
    ├── Part_B_Report_Section_EN.docx  # Formatted Word chapter (Member B)
    ├── Part_B_Handoff_CN.md           # Chinese team handoff summary (Member B)
    ├── Part_C_Report_Section_EN.md    # English report section (Member C)
    ├── Part_C_Report_Section_EN.docx  # Formatted Word chapter (Member C)
    ├── Part_C_Handoff_CN.md           # Chinese team handoff summary (Member C)
    ├── CS5487_Group_Poster.html       # Integrated print-ready group poster (A + B + C)
    └── CS5487_Poster_Summary_CN.md    # Chinese poster layout & export guide
```

## Setup & Reproducibility

1. Install Python dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run Member B's complete kernel comparison pipeline (loads `digits4000.zip` directly without manual extraction):
   ```bash
   python src/part_b_svm_kernels.py
   ```
3. Build Member B's formatted Word document (requires outputs from step 2):
   ```bash
   python src/build_part_b_docx.py
   ```
4. Run Member C's PCA (30/60/100/150) + RBF-SVM efficiency pipeline and build Word chapter:
   ```bash
   python src/part_c_pca_rbf.py
   python src/build_part_c_docx.py
   ```
5. Run Member A's combined 4-model evaluation (integrating Parts A, B, and C):
   ```bash
   python src/part_a_baseline_eval.py --part-c-dir results/part_c
   ```

## Member A evaluation

Run from the project root using the checked-in Part B results:

```bash
python src/part_a_baseline_eval.py
```

The evaluation writes these files under `results/A`:

- `results.csv` and `predictions.csv` contain the local 1-NN results and predictions in the group exchange format.
- `comparison.csv` uses the published PA-3 reference for 1-NN and the submitted OvO results for the two SVMs. The delta column is in percentage points.
- `model_runs.csv` contains per-trial configurations and timing sources in seconds. Use timings from the same machine for direct speed comparisons.
- `confusion_matrices.csv` and `confusion_pairs.csv` contain individual and pooled counts. The PNGs show pooled matrices and representative errors. `representative_samples.csv` identifies the test image and its nearest 1-NN training image in each example.

When Part C's `results.csv` and `predictions.csv` are available, pass their directory:

```bash
python src/part_a_baseline_eval.py --part-c-dir path/to/part-c-results
```

Part C's selected dimension can differ by trial. The full set of dimension-specific results goes into `model_runs.csv`. `--output-dir` lets you write a separate set of generated files.

## Shared Data Interface (`src/data_utils.py`)

Members A and C can import `load_digits4000`, `get_trial_split`, and `vec_to_image` from `src/data_utils.py` so every team member uses identical `[0, 1]` scaling, 0-based trial splits (`Trial 1` / `Trial 2`), and Fortran-order `(28, 28)` image reshaping.

## Third-Party Libraries Acknowledgment

- **LIBSVM** (Chang & Lin, 2011) via **scikit-learn** (`sklearn.svm.SVC`, Pedregosa et al., 2011).
- Standard scientific Python stack: `numpy`, `scipy`, `pandas`, `matplotlib`, `python-docx`.
