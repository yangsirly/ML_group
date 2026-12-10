# CS5487 课程项目海报整理说明（成员 C 整合版）

已将成员 A、B、C 三部分的最新实测数据与高清图表整合为可直接打印/导出 PDF 的横向学术海报：[CS5487_Group_Poster.html](file:///d:/文档/5487%20ml/Group%20Project/ML_group/docs/CS5487_Group_Poster.html)。

## 导出为高清 PDF 的方法
1. 用 Chrome 或 Edge 打开 `docs/CS5487_Group_Poster.html`。
2. 按 `Ctrl + P`（打印），目标打印机选择 **“另存为 PDF”**。
3. 布局选 **横向（Landscape）**，勾选 **“背景图形”**，缩放调为 **“适合页面宽度”**（或 85%–95% 使其刚好铺满单页），保存即可用于 Canvas 提交或现场展示。

## 海报四板块结构
- **顶部标题栏 + 4 个核心数字卡**：
  - 最高平均准确率 **95.30%**（PCA 60 维 + RBF-SVM）
  - 相对 1-NN 基准提升 **+3.70 pp**
  - 端到端预测提速 **4.44×**（60 维 vs. 784 维）
  - 交叉验证搜索提速 **~9.2×**（支持向量存储压缩 **15.2×**）
- **左栏（问题定义 + 成员 A 整体评估）**：
  - 零泄漏实验设计、四模型对比总表（1-NN / Linear SVM / RBF-SVM / PCA+RBF-SVM）
  - 四模型混淆矩阵总图（`results/A/confusion_matrices.png`）与典型错例分析图（`results/A/representative_samples.png`）
- **中栏（成员 B 核函数比较）**：
  - 784 维原始像素下 Linear SVM vs. RBF-SVM 的准确率飞跃（+4.20 pp，相对错误率降低 45.5%，McNemar 检验显著）
  - RBF 参数热力图（`fig2_rbf_svm_cv_heatmaps.png`）与 0–9 各类别提升对比图（`fig4_kernel_comparison_per_class.png`）
- **右栏（成员 C PCA 降维与效率分析 + 最终推荐）**：
  - 30 / 60 / 100 / 150 维与 784 维参照点汇总表
  - 维数-准确率-耗时对比主图（`fig2_dim_vs_accuracy_and_time.png`）与帕累托权衡/CV 耗时图（`fig4_efficiency_pareto_and_speedup.png`）
  - 最终推荐结论框：**推荐采用 60 维 PCA + RBF-SVM**
- **底部致谢栏**：三名成员分工贡献 + LIBSVM / scikit-learn 第三方库致谢。
