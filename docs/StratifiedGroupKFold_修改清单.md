# StratifiedGroupKFold替换实施计划

## 背景说明

导师指出实验存在关键问题：代码声称有"group-level leakage control"，但分类任务使用的是StratifiedKFold，只有回归使用了GroupKFold。这导致同一原始项目的增强样本可能跨fold泄漏。

**当前状态**：
- ✅ 代码已经实现StratifiedGroupKFold替代StratifiedKFold
- ⚠️ 实验结果只有1个fold，需要重新运行完整的10-fold交叉验证
- ❌ 论文中所有相关术语、指标、表格都需要更新

## 一、实验数据重新生成（最高优先级）

### 1.1 获取完整的10-fold分类实验结果

**紧急程度**：🔴 紧急
**是否需要重新运行**：否（用户已确认已完成）
**对应脚本**：main.py
**脚本调整需求**：无需调整，已支持StratifiedGroupKFold

**当前状态**：
- 用户确认完整10-fold实验已完成
- 最新的experiment_results_10fold.json是fold2的单独结果
- 完整的10-fold结果在再往前一次的实验中

**需要执行**：
- 查找并读取完整的10-fold实验结果文件
- 验证所有10个fold都成功（successful_folds=10）
- 提取新的F1均值和标准差

**预期结果**：
- 基于之前的对话，预计F1=0.988±0.008
- 所有10个fold的表达式和性能指标

### 1.2 重新运行对比实验

**紧急程度**：🟡 中等
**是否需要重新运行**：待用户确认
**对应脚本**：main.py
**脚本调整需求**：无需调整，已支持groups参数

**目的**：生成Table A.5所需的新对比数据
- PySR vs Logistic Regression, Random Forest, Gradient Boosting, SVM
- 所有模型使用相同的StratifiedGroupKFold划分

**执行命令**：
```bash
python main.py --task_type classification --comparison_only --augmentation
```

**预期输出**：
- 更新的`model_comparison_table_10fold.csv`
- 所有模型基于新的fold划分的性能指标

### 1.3 符号回归方法对比代码检查

**紧急程度**：🟢 低
**是否需要重新运行**：否（由用户手动运行）
**对应脚本**：E1实验脚本（需要找到具体位置）
**脚本调整需求**：需要检查并修改代码以支持StratifiedGroupKFold

**目的**：确保E1实验代码使用正确的划分方式
- 检查E1实验脚本是否使用StratifiedGroupKFold
- 如果使用旧的StratifiedKFold，修改为StratifiedGroupKFold
- 确认模型配置正确（特别是PySR配置）

**用户要求**：
- 只进行代码修改
- 由用户手动运行实验

**需要检查的文件**：
- E1实验相关的脚本（可能包含gplearn、PhySO对比逻辑）
- 数据加载和fold划分部分
- 确保使用groups参数

### 1.4 Policy Regret计算

**紧急程度**：🟢 低
**是否需要重新运行**：否（由用户手动运行）
**对应脚本**：`experiments/E5_policy_regret.py`
**脚本调整需求**：需要检查是否使用新的分类预测结果

**目的**：生成Table C.11所需的TP/TN/FP/FN数据
- 基于新的分类预测结果
- 重新计算Policy Regret指标

**当前状态**：
- 脚本已存在：`experiments/E5_policy_regret.py`
- 旧结果文件：`outputs/policy_regret_augmented.csv`
- 旧结果显示：PySR (TP=577, TN=120, FP=10, FN=3, Policy Regret=29.0)

**用户要求**：
- 由用户手动运行
- 需要提供运行指令

**运行指令**：
```bash
# 在获得新的分类预测结果后
python experiments/E5_policy_regret.py
```

## 二、论文文字修改

### 2.1 Abstract

**文件位置**：InvestmentSR/0.main.tex, Line 74
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：否（使用1.1的新结果）

**当前内容**：
> under 10-fold stratified cross-validation (F1-score = $0.917 \pm 0.079$)

**修改方案**：
> under 10-fold stratified group cross-validation with original-project-level grouping (F1-score = $XXX \pm XXX$)

或更详细版本：
> under 10-fold StratifiedGroupKFold cross-validation, where all augmented samples derived from the same original project were kept within the same fold (F1-score = $XXX \pm XXX$)

**注意**：$XXX \pm XXX$需要使用1.1重新运行后的新结果

### 2.2 Introduction

**文件位置**：InvestmentSR/1.introduction.tex, Line 19
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：否（使用1.1的新结果）

**当前内容**：
> (F1-score $= 0.917 \pm 0.079$ under 10-fold stratified cross-validation)

**修改方案**：
> (F1-score $= XXX \pm XXX$ under 10-fold StratifiedGroupKFold cross-validation with original-project-level grouping)

### 2.3 Section 3.4 Evaluation Framework

**文件位置**：InvestmentSR/3.research_methodology.tex
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：否

**需要修改的位置**：

#### Line 71
**当前**：
> evaluation is conducted under a 10-fold stratified cross-validation design

**修改**：
> evaluation is conducted under a 10-fold StratifiedGroupKFold cross-validation design with original-project-level grouping

#### Line 84
**当前**：
> For the classification task, we implement a 10-fold stratified cross-validation protocol

**修改**：
> For the classification task, we implement a 10-fold StratifiedGroupKFold cross-validation protocol. The original project ID is used as the grouping variable, so that all augmented samples derived from the same original project are assigned to the same fold. This design preserves approximate class balance while preventing group-level leakage across training and test folds.

#### Line 88
**当前**：
> All methods are evaluated under the same 10-fold stratified CV protocol

**修改**：
> All methods are evaluated under the same 10-fold StratifiedGroupKFold protocol, fold-wise preprocessing, and F1-based threshold selection used for the main PySR analysis.

### 2.4 Section 4.1 Data Collection

**文件位置**：InvestmentSR/4.model_implementation.tex
**紧急程度**：🟡 中等
**是否需要重新运行程序**：否

**需要添加的内容**（在数据增强描述后）：
> Each augmented sample retains the identifier of its source project. This original project ID is used as the grouping variable in cross-validation so that augmented samples generated from the same project cannot appear simultaneously in training and test folds.

### 2.5 Section 4.1 Data Preprocessing

**文件位置**：InvestmentSR/4.model_implementation.tex
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：否

**查找包含**：
> For the classification branch, feature selection was performed independently within each training fold of the stratified 10-fold cross-validation procedure.

**修改**：
> For the classification branch, feature selection was performed independently within each training fold of the 10-fold StratifiedGroupKFold procedure, using the original project ID as the grouping variable.

### 2.6 Section 4.3 Training Protocol

**文件位置**：InvestmentSR/4.model_implementation.tex, Line 122-126
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：否

**当前内容**：
> For the classification task, we implemented a 10-fold stratified cross-validation protocol...
> the fold splitting used a fixed random seed of 42 with StratifiedKFold...

**修改方案**：
> For the classification task, we implemented a 10-fold StratifiedGroupKFold cross-validation protocol. The grouping variable was the original project ID, which ensures that all Gaussian-Copula-augmented samples derived from the same original project remain within the same fold. Within each iteration, feature selection was performed using the training groups only, and StandardScaler normalization was fitted on the selected training features and then applied to the corresponding test fold. The PySR classification model was trained on the processed training data to optimize MSE and produce a symbolic decision score. For each fold, the classification threshold was selected on the training-set predictions by maximizing the F1 score over a grid in [0, 1], and the same threshold was then applied to the corresponding test fold for evaluation.

对于随机种子描述：
> For reproducibility, the fold splitting used a fixed random seed of 42 with StratifiedGroupKFold, with group labels defined by the original project IDs.

### 2.7 Section 5.1 Investment Decision Prediction

**文件位置**：InvestmentSR/5.empirical_analysis.tex
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：否（使用1.1的新结果）

**查找包含**：
> metrics are presented as mean ± standard deviation across the successful classification folds.

**修改**：
> metrics are presented as mean ± standard deviation across the ten StratifiedGroupKFold classification folds.

如果确实有失败fold，则：
> across the successful StratifiedGroupKFold classification folds

**Line 158处**：
**当前**：
> PySR achieved competitive screening performance (F1-Score = 0.917$\pm$0.079)

**修改**：
> PySR achieved competitive screening performance (F1-Score = $XXX$\pm$XXX$)

### 2.8 Appendix A Benchmark Comparisons

**文件位置**：InvestmentSR/8.appendix.tex
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：否

**需要修改的位置**：

#### 开头段落（约Line 11）
**当前**：
> All comparisons were conducted under the same 10-fold stratified cross-validation protocol

**修改**：
> All comparisons were conducted under the same 10-fold StratifiedGroupKFold cross-validation protocol, using original project IDs as group labels, with fold-wise preprocessing, StandardScaler normalization, and F1-based threshold selection to ensure fair and leakage-controlled evaluation.

#### Training Protocol段落
**当前**：
> All classification comparisons were conducted under the same 10-fold stratified CV protocol... The fold splitting used a fixed random seed of 42 with StratifiedKFold...

**修改**：
> All classification comparisons were conducted under the same 10-fold StratifiedGroupKFold protocol used in the main analysis... The fold splitting used a fixed random seed of 42 with StratifiedGroupKFold, using original project IDs as group labels...

### 2.9 Appendix B Computational Efficiency

**文件位置**：InvestmentSR/8.appendix.tex, Line 190
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：否

**当前内容**：
> For the classification branch, model development followed a 10-fold StratifiedKFold protocol with shuffle=True and random_state=42.

**修改**：
> For the classification branch, model development followed a 10-fold StratifiedGroupKFold protocol with shuffle=True and random_state=42, using original project IDs as group labels. This ensured that all augmented samples derived from the same original project were assigned to the same fold. Within each fold, correlation-based feature selection was performed on the training groups only, StandardScaler normalization was fitted on the selected training-fold features and then applied unchanged to the corresponding test fold, and the decision threshold was selected on the training-set predictions by maximizing the F1 score over a grid in [0, 1].

### 2.10 Appendix C Policy Regret

**文件位置**：InvestmentSR/8.appendix.tex
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：是（需要1.4的新混淆矩阵数据）

**查找包含**类似以下内容：
> Although predictive models are trained and cross-validated using the augmented 710-sample dataset with group-level leakage control...

**修改**：
> Predictive models are trained and cross-validated using the augmented 710-sample dataset under group-level leakage control. Specifically, the classification branch uses 10-fold StratifiedGroupKFold with original project IDs as group labels, while the regression branch uses 10-fold GroupKFold. The policy-regret analysis below aggregates results at the original project level (n = 71) to align with actual investment decisions.

### 2.11 Appendix D Original-sample Robustness Check

**文件位置**：InvestmentSR/8.appendix.tex
**紧急程度**：🟡 中等
**是否需要重新运行程序**：否

**查找包含**：
> This check is not directly comparable to the main-text CV (F1 = 0.917 ± 0.079), which uses the augmented 710-sample dataset...

**修改**：
> This check is not directly comparable to the main-text StratifiedGroupKFold CV (F1 = XXX ± XXX), which uses the augmented 710-sample dataset and the full group-aware fold-wise pipeline...

### 2.12 超参数敏感性分析段落

**文件位置**：InvestmentSR/8.appendix.tex, Line 200
**紧急程度**：🟡 中等
**是否需要重新运行程序**：否

**查找包含**：
> Each configuration was evaluated under the same 10-fold stratified CV protocol...

**修改**：
> Each configuration was evaluated under the same 10-fold StratifiedGroupKFold CV protocol with fold-wise preprocessing and F1-based threshold selection.

## 三、表格和图表修改

### 3.1 Table A.5 - 分类模型对比表

**文件位置**：InvestmentSR/8.appendix.tex, Lines 21-38
**表格标签**：\label{tab:model_comparison}
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：是（需要1.2的新对比数据）

**当前表题**：
> Investment Decision Classification Model Comparison (10-fold CV, mean $\pm$ sd)

**修改后表题**：
> Investment Decision Classification Model Comparison under 10-fold StratifiedGroupKFold CV (mean $\pm$ sd)

**表格内容需要更新**：
- PySR行：使用新的F1值
- Logistic Regression行：使用新结果
- Random Forest行：使用新结果
- Gradient Boosting行：使用新结果
- SVM行：使用新结果

**数据来源**：1.2节重新运行的`model_comparison_table_10fold.csv`

### 3.2 Table A.6 - 符号回归方法对比表

**文件位置**：InvestmentSR/8.appendix.tex, Lines 48-63
**表格标签**：\label{tab:sr_method_comparison}
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：是（需要1.3的新对比数据）

**当前表题**：
> Classification performance comparison across symbolic regression methods (10-fold CV, mean $\pm$ sd)

**修改后表题**：
> Classification Performance Comparison across Symbolic Regression Methods under 10-fold StratifiedGroupKFold CV (mean $\pm$ sd)

**表格内容需要更新**：
- PySR行：使用新的性能指标
- gplearn行：使用新结果
- PhySO行：使用新结果（包括失败fold数）

**数据来源**：1.3节重新运行的符号回归方法对比结果

### 3.3 Table C.11 - Policy Regret/混淆矩阵表

**文件位置**：InvestmentSR/8.appendix.tex, Lines 295-312
**表格标签**：\label{tab:policy_regret}
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：是（需要1.4的新混淆矩阵数据）

**需要更新**：
- TP/TN/FP/FN数值
- Policy Regret计算结果
- (U_{cs})指标

**数据来源**：1.4节重新计算的混淆矩阵数据

### 3.4 Table 1 - 变量描述统计

**文件位置**：InvestmentSR/4.model_implementation.tex, Lines 8-30
**表格标签**：\label{tab:financial_stats_en}
**紧急程度**：🟢 低（已更新）
**是否需要重新运行程序**：否

**状态**：✅ 已在之前完成更新
- 已使用Fold 2的新表达式特征
- 特征映射已更新为：x1(租赁时长), x2(利息支出), x4(工期提前数), x5(工程回款比例)

### 3.5 Table 2 - 特征类别示例

**文件位置**：InvestmentSR/4.model_implementation.tex, Lines 63-78
**表格标签**：\label{tab:engineered_features}
**紧急程度**：🟡 中等
**是否需要重新运行程序**：否

**建议**：如果表格中有example variables使用旧的特征（如x12, x13, x15），建议更新为新表达式使用的特征（x1, x2, x4, x5）以保持一致性。

### 3.6 Figure 4 - 分类决策几何图

**文件位置**：InvestmentSR/5.empirical_analysis.tex, Lines 23-27
**图表标签**：\label{fig:feature_space_visuals}
**紧急程度**：🔴 紧急
**是否需要重新运行程序**：是
**对应脚本**：scripts/plots/generate_pca_3d_decision_surface.py

**当前问题**：
- 图基于旧的Fold 2表达式
- 需要使用新的Fold 2表达式重新生成

**重新生成命令**：
```bash
python scripts/plots/generate_pca_3d_decision_surface.py
```

**脚本调整需求**：
- 确保脚本读取新的`experiment_results_10fold.json`
- 使用正确的Fold 2表达式

### 3.7 Figure A.8 - Interpretability Proxy Comparison

**文件位置**：InvestmentSR/8.appendix.tex, Lines 71-76
**图表标签**：\label{fig:interpretability_heatmap}
**紧急程度**：🟢 低
**是否需要重新运行程序**：否

**分析**：
- 如果此图只是定性解释力对比（线性模型高、SR中等、黑箱低），则不需要重新生成
- 如果图中使用了具体的PySR表达式复杂度或性能指标，则需要更新

**建议**：先检查图表内容，如果只是定性对比则无需修改

## 四、全局搜索替换

### 4.1 必须替换的术语

在所有LaTeX文件中全局搜索并替换：

1. **"StratifiedKFold" → "StratifiedGroupKFold"**
   - 例外：说明旧版本或original-sample robustness check时保留

2. **"stratified cross-validation" → "stratified group cross-validation"**

3. **"10-fold stratified CV" → "10-fold StratifiedGroupKFold CV"**

4. **"stratified 10-fold cross-validation" → "10-fold StratifiedGroupKFold cross-validation"**

5. **"successful classification folds" → "ten StratifiedGroupKFold classification folds"**
   - 例外：如果确实有失败fold

### 4.2 性能指标替换

在所有出现以下指标的地方进行替换：

1. **"F1 = 0.917 ± 0.079" 或 "F1-score = 0.917±0.079" → 使用新值**
   - 新值需要等待1.1节实验完成

2. **"0.917$\pm$0.079" → 使用新值**

## 五、执行顺序

### 阶段1：数据重新生成（必须最先完成）
1. 运行完整的10-fold分类实验（1.1）
2. 运行对比实验（1.2）
3. 运行符号回归方法对比（1.3）
4. 重新计算混淆矩阵和Policy Regret（1.4）

### 阶段2：论文文字修改（基于新数据）
5. 修改Abstract和Introduction中的性能指标
6. 修改方法章节（Section 3.4, 4.1, 4.3）
7. 修改结果章节（Section 5.1）
8. 修改附录（Appendix A, B, C, D）

### 阶段3：表格图表更新
9. 更新Table A.5内容
10. 更新Table A.6内容
11. 更新Table C.11内容
12. 重新生成Figure 4

### 阶段4：最终检查
13. 全局搜索替换遗漏的术语
14. 检查所有表格编号和引用
15. 检查所有性能指标一致性

## 六、注意事项

1. **数据依赖关系**：论文中的性能指标（如F1=0.917±0.079）必须等待阶段1完成后才能更新
2. **表格引用一致性**：修改表格标题后，确保正文中的引用也正确
3. **变量命名一致性**：确保全文使用相同的特征变量名（x1, x2, x4, x5）
4. **术语精确性**：使用"StratifiedGroupKFold"而不是简写的"SGKF"
5. **实验可复现性**：所有修改必须确保实验描述准确，可被复现

## 七、执行优先级和依赖关系

### 阶段0：准备工作（🟢 可立即开始）
1. 查找并读取完整的10-fold实验结果文件
2. 检查E1实验脚本（gplearn/PhySO对比）是否需要修改
3. 检查experiments/E5_policy_regret.py是否需要修改

### 阶段1：核心修改（🔴 高优先级）
**依赖**：阶段0完成后
1. 更新Abstract和Introduction中的性能指标（使用真实的F1值）
2. 更新Section 5.1中的性能指标
3. 修改方法章节的验证协议描述（Section 3.4, 4.1, 4.3）

### 阶段2：表格更新（🟡 中优先级）
**依赖**：阶段1完成后 + 用户运行对比实验后
1. 更新Table A.5（等待用户运行对比实验）
2. 更新Table A.6（等待用户运行E1实验）
3. 更新Table C.11（等待用户运行Policy Regret计算）

### 阶段3：附录更新（🟢 低优先级）
**依赖**：阶段1完成后
1. 更新Appendix A的方法描述
2. 更新Appendix B的计算效率描述
3. 更新Appendix C的Policy Regret描述
4. 更新Appendix D的robustness check描述

### 阶段4：图表更新（🟡 中优先级）
**依赖**：阶段1完成后
1. 重新生成Figure 4（分类决策几何图）
2. 检查Figure A.8是否需要更新

### 阶段5：最终检查（🟢 最终步骤）
1. 全局搜索替换遗漏的术语
2. 检查所有性能指标一致性
3. 检查所有表格编号和引用
4. 验证全文术语一致性

## 八、用户手动运行指令清单

### 1. 对比实验（生成Table A.5数据）
```bash
python main.py --task_type classification --comparison_only --augmentation
```

### 2. E1符号回归方法对比（生成Table A.6数据）
```bash
# 需要先确认E1实验的具体脚本位置和运行方式
# 可能的命令（需要验证）：
python experiments/E1_symbolic_regression_comparison.py
```

### 3. Policy Regret计算（生成Table C.11数据）
```bash
python experiments/E5_policy_regret.py
```

### 4. Figure 4重新生成
```bash
python scripts/plots/generate_pca_3d_decision_surface.py
```

## 九、关键注意事项和风险提示

### ⚠️ 重要风险
1. **性能指标一致性**：所有F1、Accuracy等指标必须使用最新的实验结果，不能混用旧数据
2. **表格引用匹配**：修改表格内容后，确保正文中的引用和分析也正确更新
3. **变量命名统一**：全文使用新的特征变量名（x1, x2, x4, x5），不要出现旧的x12, x13, x15
4. **术语精确性**：使用完整的"StratifiedGroupKFold"而不是简写或缩写
5. **方法描述准确性**：确保所有方法描述与实际代码实现完全一致

### ✅ 质量检查要点
1. 搜索"StratifiedKFold"，确保全部替换为"StratifiedGroupKFold"
2. 搜索"0.917"，确保所有旧性能指标都已更新
3. 检查所有表格编号和引用是否正确
4. 验证Abstract和Introduction中的数据与正文一致
5. 确认所有数学公式和变量定义正确

### 📋 修改完成检查清单
- [ ] Abstract中的性能指标已更新
- [ ] Introduction中的性能指标已更新
- [ ] Section 3.4的方法描述已修改
- [ ] Section 4.1的数据预处理描述已修改
- [ ] Section 4.3的训练协议描述已修改
- [ ] Section 5.1的性能指标已更新
- [ ] Section 5.1的表达式已替换为Fold 2表达式
- [ ] Table A.5标题和内容已更新
- [ ] Table A.6标题和内容已更新
- [ ] Table C.11内容已更新
- [ ] Table 1的变量描述已更新（已完成）
- [ ] Appendix A的方法描述已修改
- [ ] Appendix B的训练协议已修改
- [ ] Appendix C的Policy Regret描述已修改
- [ ] Appendix D的robustness check已修改
- [ ] Figure 4已重新生成
- [ ] 全局搜索替换已完成
- [ ] 所有性能指标一致性检查完成

## 十、总结

本修改计划针对导师指出的核心问题：分类任务虽然声称有"group-level leakage control"但实际使用的是StratifiedKFold而非StratifiedGroupKFold。计划涵盖了：

1. **代码层面**：✅ 已完成（StratifiedGroupKFold已实现）
2. **实验数据**：🔄 需要部分重新运行（由用户手动执行）
3. **论文修改**：📝 需要系统性更新（本文档提供详细指南）
4. **表格图表**：📊 需要更新数据和重新生成（分优先级）

**修改原则**：
- 最小化改动：只修改必须修改的内容
- 保持一致性：确保全文术语、数据、引用一致
- 准确性：所有描述必须与实际代码实现一致
- 可复现性：确保实验描述清晰准确，可被复现

**预计工作量**：
- 代码检查和修改：1-2小时
- 论文文字修改：2-3小时
- 表格更新（等待实验数据）：1小时
- 图表生成：0.5-1小时
- 最终检查和验证：1小时

**总计**：约5-8小时（不包括等待实验运行时间）

---

**文档版本**：v1.0
**最后更新**：2026-07-08
**状态**：已完成详细计划，等待用户审核和执行
