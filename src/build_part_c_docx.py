"""Build formatted Word document (docs/Part_C_Report_Section_EN.docx) from verified Part C results."""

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
RES_DIR = ROOT / "results" / "part_c"
FIG_DIR = RES_DIR / "figures"
OUT_DOCX = ROOT / "docs" / "Part_C_Report_Section_EN.docx"


def _set_cell_shading(cell, fill_hex: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def _set_cell_margins(cell, top=75, bottom=75, left=90, right=90) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for name, val in (("top", top), ("bottom", bottom), ("left", left), ("right", right)):
        node = OxmlElement(f"w:{name}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def add_styled_table(
    doc: Document,
    headers: List[str],
    rows: List[List[str]],
    highlight_row: int | None = None,
) -> None:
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
        run.font.size = Pt(8.4)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _set_cell_shading(hdr_cells[j], "1F4E79")
        _set_cell_margins(hdr_cells[j])

    for i, row in enumerate(rows):
        cells = table.rows[i + 1].cells
        bg = "E8F5E9" if (highlight_row is not None and i == highlight_row) else ("F2F6FA" if i % 2 == 1 else "FFFFFF")
        for j, text in enumerate(row):
            cells[j].text = ""
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.CENTER
            run = p.add_run(text)
            run.font.size = Pt(8.3)
            if highlight_row is not None and i == highlight_row:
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
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    r_cap = p_cap.add_run(caption)
    r_cap.italic = True
    r_cap.font.size = Pt(9.2)
    r_cap.font.color.rgb = RGBColor(0x40, 0x40, 0x40)


def build_doc() -> None:
    summary_df = pd.read_csv(RES_DIR / "pca_summary_table.csv")
    metrics = json.loads((RES_DIR / "summary_metrics.json").read_text(encoding="utf-8"))

    doc = Document()

    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.75)
        section.right_margin = Inches(0.75)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    # Title
    p_title = doc.add_paragraph()
    p_title.paragraph_format.space_after = Pt(2)
    r_title = p_title.add_run("Part C: PCA Dimensionality Reduction and Efficiency Analysis with RBF-SVM")
    r_title.bold = True
    r_title.font.size = Pt(15.5)
    r_title.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)

    p_sub = doc.add_paragraph()
    p_sub.paragraph_format.space_after = Pt(10)
    r_sub = p_sub.add_run("Prepared by Member C for integration into the CS5487 Course Project Report")
    r_sub.italic = True
    r_sub.font.size = Pt(10.0)
    r_sub.font.color.rgb = RGBColor(0x59, 0x59, 0x59)

    # Section 1: Methodology
    doc.add_heading("1. Methodology: Principal Component Analysis (PCA) + RBF-SVM", level=1)
    doc.add_paragraph(
        "Raw 28x28 handwritten digit images lie in a 784-dimensional pixel space where border pixels are largely "
        "zero and adjacent stroke pixels are highly correlated. Principal Component Analysis (PCA) [1] projects "
        "centered feature vectors onto an orthogonal d-dimensional subspace (d << 784) that captures maximum "
        "training-set variance via exact Singular Value Decomposition (SVD): X_tilde = U Sigma V^T, with "
        "projection z = W_d^T (x - mu), where W_d contains the top d right singular vectors."
    )
    add_bullet(
        doc,
        "Distance Preservation & Unsupervised Denoising: ",
        "Because the RBF kernel K(z_i, z_j) = exp(-gamma ||z_i - z_j||_2^2) depends only on squared Euclidean "
        "distances, orthogonal projection preserves dominant stroke geometry while discarding low-variance tail "
        "components dominated by writer-specific jitter and pixel noise. This both stabilizes generalization and "
        "keeps the optimal kernel bandwidth gamma remarkably invariant across dimensions.",
    )
    add_bullet(
        doc,
        "Computational Compression: ",
        "Test-time RBF-SVM evaluation scales as O(|S| * d), where |S| is the number of support vectors. "
        "Compressing d from 784 to 60 reduces kernel vector dimensionality by 13.1x while also lowering |S|, "
        "adding only a negligible O(784 * d) matrix-vector projection (~3 ms per 2,000 test images).",
    )
    add_bullet(
        doc,
        "Advantages and Disadvantages: ",
        "Advantages include 3.3x-5.4x faster end-to-end prediction, ~9x faster 3-fold CV hyperparameter search, "
        "lower memory footprint, and slightly higher test accuracy with lower cross-trial variance. Disadvantages "
        "include PCA's unsupervised objective (aggressive compression at d <= 30 can blur fine discriminative "
        "strokes) and a one-time SVD fitting cost (~0.51-0.77 s for 2,000 x 784) that pays off mainly when "
        "amortized across CV search or repeated inference.",
    )
    add_bullet(
        doc,
        "Third-Party Software Acknowledgment: ",
        f"PCA was computed via sklearn.decomposition.PCA(svd_solver='full') and RBF-SVM via LIBSVM [2] "
        f"wrapped by sklearn.svm.SVC in scikit-learn v{metrics['environment']['scikit_learn_version']} [3].",
    )

    # Section 2: Experimental Setup
    doc.add_heading("2. Experimental Setup for PCA Dimensionality Study", level=1)
    add_bullet(
        doc,
        "Shared Interface & Zero-Leakage Protocol: ",
        "Using src/data_utils.py, all 4,000 digits4000 images are scaled to [0, 1] (X / 255.0). Trial 1 and "
        "Trial 2 (2,000 train / 2,000 writer-disjoint test each) are processed independently. We evaluate "
        "d in {30, 60, 100, 150} against Member B's unreduced 784-dim RBF-SVM reference.",
    )
    add_bullet(
        doc,
        "Strict In-Fold PCA Fitting & Identical CV Grid: ",
        "Inside 3-fold stratified CV (random_state=42), PCA is fitted exclusively on each training fold "
        "(1,333-1,334 samples) before projecting training and validation folds. For each (trial, d), we search "
        "the exact same 9x9 logarithmic grid as Member B (C in [0.03, 300], gamma in [1e-4, 1.0]), breaking "
        "exact CV ties toward smaller C then smaller gamma. Joint PCA dimension selection per trial chooses "
        "the dimension maximizing mean 3-fold CV accuracy without inspecting test results.",
    )
    add_bullet(
        doc,
        "Same-Hardware Timing & Statistical Testing: ",
        f"Final PCA and SVM timings are 5-run single-threaded averages on an AMD64 "
        f"{metrics['environment']['cpu_count']}-thread Windows 11 workstation (Python {metrics['environment']['python_version']}). "
        "Member B's 784-dim optimum (C=3, gamma=0.03) was re-timed on the same machine (confirming identical "
        "95.20% / 94.75% test accuracy and 1,532 / 1,512 SVs) for apples-to-apples speedups. Exact two-sided "
        "McNemar's tests compare each PCA dimension against 784-dim RBF-SVM on all 4,000 pooled test predictions.",
    )

    # Section 3: Results
    doc.add_heading("3. Experimental Results and Efficiency Analysis", level=1)
    doc.add_heading("3.1 Variance Spectrum and Qualitative Reconstruction", level=2)
    doc.add_paragraph(
        "Across both training splits, cumulative explained variance rises rapidly: d=30 retains 73.90% of pixel "
        "variance, d=60 captures 86.05%, d=100 exceeds 90% (92.14%), and d=150 exceeds 95% (95.44%). As shown "
        "in Figure 1, d=60 already reconstructs clean digit strokes and loops while smoothing away faint pixel noise."
    )
    add_figure(
        doc,
        FIG_DIR / "fig1_pca_explained_variance.png",
        "Figure 1: PCA cumulative explained variance across Trials 1 & 2 and qualitative digit reconstructions (Trial 1).",
    )

    doc.add_heading("3.2 Dimension vs. Accuracy, Support Vectors, and Runtime", level=2)
    doc.add_paragraph(
        "Table 1 and Figure 2 summarize accuracy, support vector counts, and same-hardware runtimes across "
        "all four PCA dimensions alongside the 784-dimensional RBF-SVM reference."
    )

    headers = [
        "Dim (d)",
        "Var (%)",
        "CV Acc",
        "T1 / T2 Test",
        "Mean ± Std",
        "vs. 784",
        "Mean SVs",
        "SVM Tr / Pr (s)",
        "Pred Speedup",
        "CV 1-Core (s)",
    ]
    table_rows = []
    for _, r in summary_df.iterrows():
        d = int(r["dim"])
        dim_lbl = f"{d} ★" if d == 60 else ("784 (Ref)" if d == 784 else str(d))
        mean_str = "94.98%" if d == 784 else f"{r['mean_test_acc']*100:.2f}%"
        delta_str = "0.00 pp" if d == 784 else f"{r['delta_vs_784_pp']:+.2f} pp"
        cv_str = f"{r['mean_cv_single_core_s']:.1f}*" if d == 784 else f"{r['mean_cv_single_core_s']:.1f}"
        table_rows.append([
            dim_lbl,
            f"{r['explained_var_mean']*100:.1f}%",
            f"{r['mean_cv_acc']*100:.2f}%",
            f"{r['trial1_test_acc']*100:.2f}% / {r['trial2_test_acc']*100:.2f}%",
            f"{mean_str} ± {r['std_test_acc']*100:.2f}%",
            delta_str,
            f"{r['mean_n_sv']:.0f} ({r['mean_sv_ratio']*100:.1f}%)",
            f"{r['mean_train_s_same_hw']:.3f} / {r['mean_predict_s_same_hw']:.3f}",
            f"{r['predict_speedup_vs_784']:.2f}x",
            cv_str,
        ])
    add_styled_table(doc, headers, table_rows, highlight_row=1)

    p_note = doc.add_paragraph()
    p_note.paragraph_format.space_before = Pt(3)
    p_note.paragraph_format.space_after = Pt(6)
    r_note = p_note.add_run(
        "Table 1: PCA + RBF-SVM vs. 784-dim RBF-SVM reference. ★ marks the dimension selected independently "
        "by 3-fold CV in both trials (d=60). *784-dim single-core CV search time is Member B's reference."
    )
    r_note.italic = True
    r_note.font.size = Pt(8.8)

    add_figure(
        doc,
        FIG_DIR / "fig2_dim_vs_accuracy_and_time.png",
        "Figure 2: Dimension (30, 60, 100, 150, 784) vs. classification accuracy, end-to-end runtime, and speedup.",
    )

    add_bullet(
        doc,
        "PCA Denoising Improves Generalization: ",
        "Every PCA dimension matches or outperforms 784-dim RBF-SVM (94.98%). Both d=60 and d=100 achieve the "
        "highest mean test accuracy of 95.30% ± 0.07% (+0.33 pp over 784-dim RBF-SVM, +3.70 pp over 1-NN, and "
        "+4.53 pp over Linear SVM), while shrinking cross-trial standard deviation 4.5x (0.32% -> 0.07%). "
        "Pooled McNemar tests confirm consistent net wins over 784-dim: d=60 (+13 net, p=0.066; Trial 2 p=0.041), "
        "d=100 (+13 net, p=0.024), and d=150 (+12 net, p=0.0075).",
    )
    add_bullet(
        doc,
        "Bandwidth Stability (Figure 3): ",
        "All eight (trial, dim) runs select gamma* = 0.03 and seven of eight select C* = 3, because orthogonal "
        "PCA preserves the dominant squared-distance scale. Lower dimensions (d=30, 60) also widen the safe "
        "operating region at gamma=0.1 (91.1%-93.7% CV vs. 78.3%-83.9% in 784 dims).",
    )
    add_figure(
        doc,
        FIG_DIR / "fig3_pca_cv_heatmaps.png",
        "Figure 3: Mean 3-fold CV accuracy heatmaps across (C, gamma) for PCA dimensions 30, 60, 100, and 150.",
        width_in=6.1,
    )

    doc.add_heading("3.3 Runtime Amortization and Recommended Dimension (d = 60)", level=2)
    doc.add_paragraph(
        "Disaggregating timing costs (Figures 2b and 4) highlights where PCA delivers its largest computational "
        "payoffs. At test time, projecting 2,000 images takes only 0.0024-0.0038 s (<2% of total inference), "
        "yielding a 4.44x end-to-end prediction speedup at d=60 (0.760 s -> 0.171 s) and 5.39x at d=30. "
        "While exact full SVD fitting takes 0.51-0.77 s once per training set, during 81-configuration 3-fold CV "
        "it is computed only once per fold and reused across all 81 SVM fits, slashing single-core-equivalent "
        "search time ~9.2x at d=60 (715.9 s -> 77.6 s)."
    )
    add_figure(
        doc,
        FIG_DIR / "fig4_efficiency_pareto_and_speedup.png",
        "Figure 4: Accuracy-inference latency Pareto frontier and 3-fold CV search cost across dimensions.",
    )
    add_figure(
        doc,
        FIG_DIR / "fig5_per_class_and_mcnemar.png",
        "Figure 5: Pooled per-class test accuracy comparison between PCA d=60 + RBF-SVM and raw 784-dim RBF-SVM.",
        width_in=6.0,
    )
    doc.add_paragraph(
        "Conclusion — Why d = 60 Is Most Worth Adopting: Both trials independently choose d=60 via zero-leakage "
        "3-fold CV (94.45% and 94.75% CV). On the Pareto frontier, d=60 achieves peak accuracy (95.30% ± 0.07%), "
        "improves 7 of 10 digit classes (especially '2' and '9' by +1.25 pp each), reduces support-vector storage "
        "by 15.2x (92.3% dimension compression and 14.1% fewer SVs), speeds up end-to-end prediction by 4.44x, "
        "and cuts CV search time by ~9.2x. Larger dimensions (d=100, 150) add latency without improving mean "
        "accuracy, whereas d=30 sacrifices 0.25 pp accuracy (hurting digits '3', '4', and '6') for only 30 ms "
        "faster batch prediction."
    )

    # References
    doc.add_heading("References", level=1)
    for ref in [
        "[1] Jolliffe, I. T. (2002). Principal Component Analysis (2nd ed.). Springer.",
        "[2] Chang, C.-C., & Lin, C.-J. (2011). LIBSVM: A library for support vector machines. ACM TIST, 2(3), 1-27.",
        "[3] Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. JMLR, 12, 2825-2830.",
    ]:
        p = doc.add_paragraph(ref)
        p.paragraph_format.space_after = Pt(2)

    OUT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_DOCX)
    print(f"Successfully built {OUT_DOCX.resolve()}")


if __name__ == "__main__":
    build_doc()
