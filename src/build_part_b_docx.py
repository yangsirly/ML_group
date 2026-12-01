"""Build formatted Word document (docs/Part_B_Report_Section_EN.docx) from verified results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "part_b"
FIG_DIR = RES_DIR / "figures"
OUT_DOCX = ROOT / "docs" / "Part_B_Report_Section_EN.docx"


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def _set_cell_margins(cell, top=80, bottom=80, left=100, right=100) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_styled_table(doc: Document, headers: List[str], rows: List[List[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for j, text in enumerate(headers):
        hdr_cells[j].text = ""
        p = hdr_cells[j].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(9.0)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _set_cell_shading(hdr_cells[j], "1F4E79")
        _set_cell_margins(hdr_cells[j])

    for i, row in enumerate(rows):
        cells = table.rows[i + 1].cells
        bg = "F2F6FA" if i % 2 == 1 else "FFFFFF"
        for j, text in enumerate(row):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(text)
            run.font.size = Pt(8.8)
            if i == 2 and j in (0, 1, 2, 3):  # highlight RBF-SVM OvO row
                run.bold = True
            _set_cell_shading(cells[j], bg)
            _set_cell_margins(cells[j])


def add_bullet(doc: Document, lead: str, body: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    r1 = p.add_run(lead)
    r1.bold = True
    r1.font.size = Pt(10.5)
    r2 = p.add_run(body)
    r2.font.size = Pt(10.5)


def add_figure(doc: Document, img_path: Path, caption: str, width_in: float = 6.3) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r_cap = p_cap.add_run(caption)
    r_cap.italic = True
    r_cap.font.size = Pt(9.2)
    r_cap.font.color.rgb = RGBColor(0x33, 0x33, 0x33)


def main() -> None:
    summary = json.loads((RES_DIR / "summary_metrics.json").read_text(encoding="utf-8"))
    per_class_df = pd.read_csv(RES_DIR / "per_class_accuracy.csv")
    ova_df = pd.read_csv(RES_DIR / "ova_ablation_results.csv")

    knn = summary["reference_1nn_baseline"]
    lin = summary["linear_svm_ovo"]
    rbf = summary["rbf_svm_ovo"]
    cmp = summary["comparisons"]
    mc_p = cmp["mcnemar_pooled"]
    mc_1 = cmp["mcnemar_trial_1"]
    mc_2 = cmp["mcnemar_trial_2"]

    ova_lin = ova_df[ova_df["kernel"] == "linear"].sort_values("trial")
    ova_rbf = ova_df[ova_df["kernel"] == "rbf"].sort_values("trial")
    ova_lin_t1, ova_lin_t2 = ova_lin.iloc[0], ova_lin.iloc[1]
    ova_rbf_t1, ova_rbf_t2 = ova_rbf.iloc[0], ova_rbf.iloc[1]
    ova_lin_mean = 0.5 * (ova_lin_t1["test_acc"] + ova_lin_t2["test_acc"])
    ova_lin_std = float(ova_lin["test_acc"].std(ddof=1))
    ova_rbf_mean = 0.5 * (ova_rbf_t1["test_acc"] + ova_rbf_t2["test_acc"])
    ova_rbf_std = float(ova_rbf["test_acc"].std(ddof=1))

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)

    for sec in doc.sections:
        sec.top_margin = Inches(0.85)
        sec.bottom_margin = Inches(0.85)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    title = doc.add_heading("Part B: Kernel Function Comparison on 784-Dimensional Pixel Features", level=1)
    title.runs[0].font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
    sub = doc.add_paragraph("Prepared by Member B for integration into the CS5487 Course Project Report")
    sub.runs[0].italic = True
    sub.runs[0].font.color.rgb = RGBColor(0x55, 0x55, 0x55)

    # 1. Methodology
    doc.add_heading("1. Methodology: Linear vs. RBF Support Vector Machines", level=2)
    doc.add_paragraph(
        "Given a binary training set {(x_i, y_i)} with 784-dimensional feature vectors x_i in R^784 and labels "
        "y_i in {-1, +1}, a soft-margin Support Vector Machine (SVM) [1] finds a maximum-margin separating hyperplane "
        "w^T phi(x) + b = 0 by minimizing (1/2)||w||^2 + C * sum(xi_i) subject to y_i(w^T phi(x_i) + b) >= 1 - xi_i "
        "and xi_i >= 0. Here C > 0 balances margin maximization against training margin violations. Solving the dual "
        "expresses the classifier entirely through kernel evaluations K(x_i, x_j) = <phi(x_i), phi(x_j)>: "
        "f(x) = sum_{i in S} alpha_i * y_i * K(x_i, x) + b, where S denotes the set of support vectors (alpha_i > 0)."
    )
    add_bullet(
        doc,
        "Linear Kernel — K_lin(x, z) = x^T z: ",
        "Uses the identity feature map in R^784, producing one global hyperplane per binary subproblem with only one "
        "regularization hyperparameter C. Fast to train and interpret, but unable to separate non-convex or curved digit manifolds.",
    )
    add_bullet(
        doc,
        "RBF (Gaussian) Kernel — K_rbf(x, z) = exp(-gamma * ||x - z||_2^2): ",
        "Implicitly maps inputs into an infinite-dimensional Hilbert space, creating smooth nonlinear decision boundaries "
        "governed by local Euclidean similarity. Controlled by C and bandwidth gamma > 0: small gamma approaches linear behavior, "
        "whereas excessively large gamma shrinks support vector influence radii and overfits training samples.",
    )
    add_bullet(
        doc,
        "Multi-Class Decomposition (OvO vs. OvA): ",
        "LIBSVM natively applies One-vs-One (OvO, 45 pairwise classifiers on balanced 400-sample subsets with majority voting), "
        "whereas PA-3 discusses One-vs-All (OvA, 10 binary 1-vs-rest classifiers selected by maximum margin confidence). "
        "We evaluate OvO as our primary pipeline and include a CV-tuned OvA ablation.",
    )
    doc.add_paragraph(
        "Third-Party Software Acknowledgment: All SVMs were implemented using LIBSVM [3] via scikit-learn v"
        f"{summary['metadata']['scikit_learn_version']} (sklearn.svm.SVC and OneVsRestClassifier) [4]."
    )

    # 2. Experimental Setup
    doc.add_heading("2. Experimental Setup for Kernel Comparison", level=2)
    add_bullet(
        doc,
        "Dataset & Scaling: ",
        f"digits4000 [2] (4,000 grayscale 28x28 images, 400 per class 0-9). Pixel values are flattened to 784 dimensions "
        f"and deterministically scaled to [0, 1] by dividing by 255.0 (scaling wall-clock time: {summary['metadata']['scaling_time_sec']:.4f} s).",
    )
    add_bullet(
        doc,
        "Writer-Disjoint Two-Trial Split & Zero Leakage: ",
        "Trial 1 and Trial 2 (each 2,000 train / 2,000 test, 200 per class, zero shared writers) are processed independently. "
        "Hyperparameters are selected strictly via 3-fold stratified cross-validation (random_state=42) on each trial's 2,000 training images; "
        "test sets are never consulted during model selection.",
    )
    add_bullet(
        doc,
        "Hyperparameter Grids & Tie-Breaking: ",
        "Linear SVM OvO searches 15 values of C in [1e-4, 1000]; RBF-SVM OvO searches 9 x 9 = 81 (C, gamma) pairs "
        "with C in {0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300} and gamma in {1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3, 1.0}. "
        "Exact CV ties break in favor of smallest C, then smallest gamma. Cross-trial std uses ddof=1, and final fit/predict "
        "timings are averaged over 5 single-threaded LIBSVM runs.",
    )

    # 3. Experimental Results
    doc.add_heading("3. Experimental Results and Kernel Analysis", level=2)
    doc.add_heading("3.1 Overall Kernel Comparison & Nonlinear Gain", level=3)

    headers = [
        "Model (784-d Pixels)", "Trial 1", "Trial 2", "Mean +/- Std",
        "Best Params (T1 / T2)", "Mean SVs (%)", "Train (s)", "Pred (s)"
    ]
    rows = [
        [
            "1-NN Baseline (Euclidean, PA-3)",
            f"{knn['trial_1']*100:.2f}%", f"{knn['trial_2']*100:.2f}%",
            f"{knn['mean']*100:.2f}% +/- {knn['std_reported_in_pdf']*100:.2f}%",
            "k = 1", "—", "—", "—",
        ],
        [
            "Linear SVM (LIBSVM OvO)",
            f"{lin['trial_1']['test_acc']*100:.2f}%", f"{lin['trial_2']['test_acc']*100:.2f}%",
            f"{lin['mean_test_acc']*100:.2f}% +/- {lin['std_test_acc_ddof1']*100:.2f}%",
            f"C={lin['trial_1']['best_C']:g} / C={lin['trial_2']['best_C']:g}",
            f"{lin['mean_n_sv']:.0f} ({lin['mean_sv_pct']:.1f}%)",
            f"{lin['mean_train_time_sec']:.4f}", f"{lin['mean_pred_time_sec']:.4f}",
        ],
        [
            "RBF-SVM (LIBSVM OvO)",
            f"{rbf['trial_1']['test_acc']*100:.2f}%", f"{rbf['trial_2']['test_acc']*100:.2f}%",
            f"{rbf['mean_test_acc']*100:.2f}% +/- {rbf['std_test_acc_ddof1']*100:.2f}%",
            f"C={rbf['trial_1']['best_C']:g}, g={rbf['trial_1']['best_gamma']:g} / C={rbf['trial_2']['best_C']:g}, g={rbf['trial_2']['best_gamma']:g}",
            f"{rbf['mean_n_sv']:.0f} ({rbf['mean_sv_pct']:.1f}%)",
            f"{rbf['mean_train_time_sec']:.4f}", f"{rbf['mean_pred_time_sec']:.4f}",
        ],
        [
            "Linear SVM (OvA Ablation)",
            f"{ova_lin_t1['test_acc']*100:.2f}%", f"{ova_lin_t2['test_acc']*100:.2f}%",
            f"{ova_lin_mean*100:.2f}% +/- {ova_lin_std*100:.2f}%",
            f"C={ova_lin_t1['best_C']:g} / C={ova_lin_t2['best_C']:g}",
            f"{0.5*(ova_lin_t1['n_sv_sum_across_classifiers']+ova_lin_t2['n_sv_sum_across_classifiers']):.1f} (sum)",
            f"{0.5*(ova_lin_t1['train_time_sec']+ova_lin_t2['train_time_sec']):.4f}",
            f"{0.5*(ova_lin_t1['pred_time_sec']+ova_lin_t2['pred_time_sec']):.4f}",
        ],
        [
            "RBF-SVM (OvA Ablation)",
            f"{ova_rbf_t1['test_acc']*100:.2f}%", f"{ova_rbf_t2['test_acc']*100:.2f}%",
            f"{ova_rbf_mean*100:.2f}% +/- {ova_rbf_std*100:.2f}%",
            f"C={ova_rbf_t1['best_C']:g}, g={ova_rbf_t1['best_gamma']:g} / C={ova_rbf_t2['best_C']:g}, g={ova_rbf_t2['best_gamma']:g}",
            f"{0.5*(ova_rbf_t1['n_sv_sum_across_classifiers']+ova_rbf_t2['n_sv_sum_across_classifiers']):.1f} (sum)",
            f"{0.5*(ova_rbf_t1['train_time_sec']+ova_rbf_t2['train_time_sec']):.4f}",
            f"{0.5*(ova_rbf_t1['pred_time_sec']+ova_rbf_t2['pred_time_sec']):.4f}",
        ],
    ]
    add_styled_table(doc, headers, rows)
    p_note = doc.add_paragraph(
        "Table 1: 784-dimensional kernel comparison summary across Trial 1 and Trial 2 (2,000 train / 2,000 test each). "
        "Exact unrounded 2-trial means are 90.775% (Linear OvO), 94.975% (RBF OvO), and 95.425% (RBF OvA)."
    )
    p_note.runs[0].italic = True
    p_note.runs[0].font.size = Pt(9.0)

    doc.add_paragraph(
        f"Quantifying the Nonlinear Improvement: On 784-dimensional pixels, Linear SVM OvO reaches {lin['mean_test_acc']*100:.2f}% "
        f"mean accuracy ({lin['trial_1']['test_acc']*100:.2f}% in Trial 1, {lin['trial_2']['test_acc']*100:.2f}% in Trial 2), "
        f"trailing the local 1-NN baseline ({knn['mean']*100:.2f}%) by {cmp['linear_minus_1nn_mean']*100:+.2f} pp because global "
        "hyperplanes cannot accommodate curved stroke-slant and loop-closure manifolds. Switching to the RBF kernel lifts mean accuracy "
        f"to {rbf['mean_test_acc']*100:.2f}% ({rbf['trial_1']['test_acc']*100:.2f}% in Trial 1, {rbf['trial_2']['test_acc']*100:.2f}% in Trial 2), "
        f"achieving a +{cmp['rbf_minus_linear_mean']*100:.2f} pp gain over Linear SVM ({cmp['rbf_relative_error_reduction_vs_linear']*100:.2f}% "
        f"relative error reduction, cutting pooled errors from {lin['trial_1']['n_errors']+lin['trial_2']['n_errors']} to "
        f"{rbf['trial_1']['n_errors']+rbf['trial_2']['n_errors']} out of 4,000) and +{cmp['rbf_minus_1nn_mean']*100:.2f} pp over 1-NN "
        f"({cmp['rbf_relative_error_reduction_vs_1nn']*100:.2f}% relative error reduction). Paired McNemar tests confirm overwhelming "
        f"statistical significance: pooled across 4,000 test images, RBF fixes {mc_p['linear_wrong_rbf_right']} Linear errors while "
        f"introducing only {mc_p['linear_right_rbf_wrong']} regressions (chi^2 = {mc_p['mcnemar_chi2_continuity']:.2f}, "
        f"p = {mc_p['exact_two_sided_p']:.2e}; Trial 1 p = {mc_1['exact_two_sided_p']:.2e}, Trial 2 p = {mc_2['exact_two_sided_p']:.2e})."
    )

    # 3.2 Hyperparameter Sensitivity
    doc.add_heading("3.2 Hyperparameter Sensitivity Analysis", level=3)
    doc.add_paragraph(
        f"Figure 1 shows Linear SVM tuning across C in [1e-4, 1000]. Small C (<= 1e-3) over-regularizes the margin, retaining "
        f"~95-100% of training points as support vectors and underfitting validation folds. Both trials peak cleanly at C* = 0.03 "
        f"({lin['trial_1']['best_cv_acc']*100:.2f}% CV in Trial 1; {lin['trial_2']['best_cv_acc']*100:.2f}% CV in Trial 2). "
        "For C >= 0.3, training accuracy reaches 100% while CV accuracy plateaus slightly lower (~90.35%), indicating mild overfitting."
    )
    add_figure(doc, FIG_DIR / "fig1_linear_svm_cv_curve.png",
               "Figure 1: Linear SVM 3-fold CV accuracy, training-fold accuracy, and support vector ratio versus C.")

    doc.add_paragraph(
        f"Figures 2 and 3 illustrate the RBF-SVM (C, gamma) landscape. Both independent trials select the interior point C* = 3, gamma* = 0.03 "
        f"({rbf['trial_1']['best_cv_acc']*100:.2f}% CV in Trial 1; {rbf['trial_2']['best_cv_acc']*100:.2f}% CV in Trial 2). "
        "At small gamma (1e-4 to 1e-3), the wide Gaussian kernel mimics linear behavior and underfits; around gamma in [0.01, 0.03], "
        "curved local boundaries push CV > 3 pp above Linear SVM; for gamma >= 0.1, training accuracy hits 100% while CV collapses "
        "(to ~29% at gamma=0.3 and ~14% at gamma=1.0) due to support vector localization and overfitting. At fixed gamma* = 0.03, "
        "CV accuracy rises sharply up to C=3 and remains stable across C in [3, 300]."
    )
    add_figure(doc, FIG_DIR / "fig2_rbf_svm_cv_heatmaps.png",
               "Figure 2: RBF-SVM 3-fold cross-validation accuracy (%) across the 9 x 9 (C, gamma) logarithmic grid.")
    add_figure(doc, FIG_DIR / "fig3_rbf_svm_param_slices.png",
               "Figure 3: 1D sensitivity slices for gamma at C* = 3 (left) and C at gamma* = 0.03 (right) compared against Linear CV.")

    # 3.3 OvO vs OvA & Complexity
    doc.add_heading("3.3 Multi-Class Decomposition (OvO vs. OvA) and Computational Trade-offs", level=3)
    doc.add_paragraph(
        "In the supplementary PA-3 1-vs-all ablation, Linear OvA drops to 88.70% (-2.08 pp vs. Linear OvO) because a single hyperplane "
        "struggles to separate one digit from nine heterogeneous digits combined. Conversely, RBF OvA reaches 95.43% (+0.45 pp above RBF OvO), "
        "since flexible RBF boundaries model multimodal rest-classes while calibrating all 10 margin scores on the full 2,000-sample training set. "
        "However, RBF OvA trains 10 full 2,000-sample problems (summed SVs = 5,390.5) and is 4.25x slower to train (1.880 s) and 3.03x slower to "
        "predict (2.563 s) than RBF OvO. Even within OvO, switching from Linear to RBF increases unique support vectors from 1,008.0 (50.40%) to "
        "1,522.0 (76.10%), slows training 3.09x (0.1429 s -> 0.4421 s), slows prediction 4.72x (0.1789 s -> 0.8445 s), and increases single-core "
        "CV search time ~7.1x (~100 s -> ~716 s per trial)—directly motivating Member C's PCA dimensionality-reduction experiments."
    )

    # 3.4 Per-class & Error Analysis
    doc.add_heading("3.4 Per-Class Accuracy, Confusion Patterns, and Representative Errors", level=3)
    cls_headers = ["Digit", "Linear Mean", "RBF Mean", "Gain (pp)"]
    cls_rows = [
        [
            str(int(r["digit"])),
            f"{r['linear_mean_acc']*100:.2f}%",
            f"{r['rbf_mean_acc']*100:.2f}%",
            f"{r['rbf_minus_linear_acc']*100:+.2f}",
        ]
        for _, r in per_class_df.iterrows()
    ]
    add_styled_table(doc, cls_headers, cls_rows)
    p_cls_cap = doc.add_paragraph("Table 2: Mean per-class test accuracy across Trial 1 and Trial 2 (400 test samples per digit).")
    p_cls_cap.runs[0].italic = True
    p_cls_cap.runs[0].font.size = Pt(9.0)

    add_figure(doc, FIG_DIR / "fig4_kernel_comparison_per_class.png",
               "Figure 4: Overall accuracy vs. 1-NN baseline (left) and per-class mean accuracy gains of RBF-SVM over Linear SVM (right).")
    add_figure(doc, FIG_DIR / "fig5_confusion_matrices.png",
               "Figure 5: Pooled confusion matrices (N = 4,000) for Linear SVM, RBF-SVM, and their difference (RBF minus Linear).")

    doc.add_paragraph(
        "As shown in Table 2 and Figures 4-5, curved and topologically diverse digits exhibit the largest nonlinear gains: digits 5 and 8 "
        "each jump by +11.50 pp (82.25% -> 93.75%), digit 3 by +5.25 pp, and digit 2 by +4.25 pp. Pooled confusion differences confirm major "
        "error reductions on 8->1 (19 -> 1, -18), 5->3 (23 -> 9, -14), 8->5 (19 -> 5, -14), 3->5 (16 -> 7, -9), 5->6 (13 -> 5, -8), and "
        "6->5 (10 -> 2, -8). Remaining RBF errors cluster around structural shape similarities such as 4<->9 (10 and 9 errors) and 5<->3 (9 and 7 errors). "
        "Figure 6 visualizes representative Trial 1 corrections alongside hard residual failures caused by extreme slant, broken loops, or stray strokes."
    )
    add_figure(doc, FIG_DIR / "fig6_disagreement_samples.png",
               "Figure 6: Representative Trial 1 test images where RBF-SVM corrects Linear errors (top) vs. remaining RBF failures (bottom).")

    # 4. Contribution & References
    doc.add_heading("4. Member B Contribution Statement", level=2)
    doc.add_paragraph(
        "Member B implemented the shared data-loading pipeline (src/data_utils.py) and kernel comparison experiments (src/part_b_svm_kernels.py), "
        "executed 3-fold stratified CV and writer-disjoint test evaluations for Linear SVM and RBF-SVM (both OvO and OvA), conducted McNemar "
        "significance testing and error/confusion analyses, produced Figures 1-6, authored this report chapter, and consolidated the project source code."
    )

    doc.add_heading("References", level=2)
    refs = [
        "[1] Cortes, C., & Vapnik, V. (1995). Support-vector networks. Machine Learning, 20(3), 273-297.",
        "[2] LeCun, Y., Bottou, L., Bengio, Y., & Haffner, P. (1998). Gradient-based learning applied to document recognition. Proc. IEEE, 86(11), 2278-2324.",
        "[3] Chang, C.-C., & Lin, C.-J. (2011). LIBSVM: A library for support vector machines. ACM TIST, 2(3), 1-27.",
        "[4] Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. JMLR, 12, 2825-2830.",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(2)
        p.runs[0].font.size = Pt(9.5)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Saved Word document to {OUT_DOCX}")


if __name__ == "__main__":
    main()
