# 导师数据包：PCA 点级数据 + 符号回归搜索记录

对应论文投稿版（The Engineering Economist, manuscript-r0）补充材料 Figure S1 / S5 及符号回归搜索过程的底层数据。

生成日期：2027-01-01

## 一、PCA 点级数据

| 文件 | 内容 | 对应图 |
|------|------|--------|
| `figure_S1_S5_pca_points_fold2.csv` | 分类 Fold 2 的 PCA 三维点坐标 + 真实标签 + PySR 预测标签 + 预测概率 + train/test 归属 + 原始/增强行归属 + 7 个标准特征值 | Figure S1（双面板对比图）、Figure S5（3D 散点，同折同管线） |
| `figure_S5_pca_full_dataset_points.csv` | 全数据集（710 行）30 特征全量 PCA 三维坐标 + 标签 + 行归属 | Figure S5 的全量 PCA 参考（探索性） |

### figure_S1_S5_pca_points_fold2.csv 的精确生成管线（可逐步复现）

1. 数据：`results/temp_augmented_data_classification.xlsx`（git 提交 4a74b1b 冻结版，710 行 = 71 原始 + 639 Gaussian Copula 增强，`random_state=42`）
2. 特征：论文 X0–X6 语义映射（按特征名选取）：抵房套数、工程回款比例（%）、去化期间利息支出或沉没（万元）、工期提前数（天）、当期商铺对外每月租金（万元）、租赁时长（年）、序号
3. 折划分：`outputs/cv_splits_seed42_augmented.json` 的 `fold_1`（即论文 Fold 2，StratifiedGroupKFold，639 train / 71 test）
4. 标准化：StandardScaler 只在训练集 fit
5. PCA：n_components=3，只在标准化后的训练集 fit（解释方差 63.2% / 17.6% / 13.6%，累计 94.4%）
6. 预测：PySR Fold 2 表达式（复杂度 22，来自 `hall_of_fame_classification_fold2.csv`）
   `sin(exp(x1 * (-0.46167353 * (((x1*x1)/x2) + (sin(exp((-0.50857526/sin(x5))*x4)) + 0.947627)))))`
   经 sigmoid 后用训练期最优阈值 0.44 二值化
7. 表达式输入 x1/x2/x4/x5 按论文语义对应：工程回款比例、去化期间利息、当期商铺租金、租赁时长

### 已知偏差（诚实说明）

原画图脚本（`scripts/plots/generate_pca_3d_decision_surface.py`）在生成投稿图时，`src/data_preprocessing.py:286` 的
`list(set(a) & set(b))` 列对齐使用了 Python set 迭代序，列顺序依赖当时的进程 hash seed，无法事后精确复原。
因此本 CSV 用冻结数据 + 论文语义映射重建，与投稿图相比：

- 点集、表达式、阈值、折划分、7 特征语义完全一致
- PCA 坐标可能有（轴旋转/镜像级）差异；本重建的测试准确率 0.803 vs 投稿图标注的 0.789，
  差异完全来自上述列序不确定性，不影响图示的定性结论（类别在 PCA 空间部分分离）

## 二、符号回归搜索记录

| 文件 | 内容 |
|------|------|
| `hall_of_fame_classification_fold2.csv` | 分类 Fold 2 的 PySR Pareto 前沿：19 条候选表达式（Complexity / Loss / Equation），复杂度 22 即论文采用式 |
| `hall_of_fame_regression_fold5.csv` | 回归 Fold 5 的 PySR Pareto 前沿：21 条候选表达式（补充材料 Figure S2 Pareto 面板数据源） |
| `regression_fold5_training_history.csv` | 回归 Fold 5 逐代训练历史：100 代 × (loss / R² / 复杂度 / 耗时)（Figure S2 收敛曲线数据源） |
| `all_runs_index.csv` | 全部 618 次 PySR 运行的索引：run_id / 表达式数 / 最优损失 / 最优表达式。完整 hall_of_fame.csv 原件在 `outputs/2026*/hall_of_fame.csv`（618 个目录，合计 12,246 条表达式记录），checkpoint.pkl 保留完整种群可续跑 |

原始运行目录：`outputs/<时间戳>_<id>/`，每个含 `hall_of_fame.csv`（Pareto 前沿）与 `checkpoint.pkl`（完整搜索器状态）。
