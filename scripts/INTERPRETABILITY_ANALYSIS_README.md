# 解释性后处理分析使用说明

## 📋 分析脚本清单

已创建完整的解释性后处理分析脚本，用于对符号回归结果进行深度解释性分析：

### 核心分析脚本

1. **`derivative_analysis.py`** - 偏导数/边际效应分析
   - 对分类和回归公式分别求偏导数
   - 计算每个变量的边际影响
   - 生成管理解释表格

2. **`sensitivity_analysis.py`** - 标准化敏感性分析
   - 计算变量的标准化敏感性
   - 进行变量重要性排序
   - 避免传统弹性分析的缺陷

3. **`extremum_analysis.py`** - 约束极值/阈值分析
   - 在样本范围内寻找公式极值
   - 识别边界投资项目
   - 生成业务场景配置

4. **`business_scenario.py`** - 业务场景试算分析
   - 演示模型预测到管理决策的转换
   - 生成说明性案例研究
   - 提供完整的决策框架

5. **`run_interpretability_analysis.py`** - 主运行脚本
   - 一键运行所有分析模块
   - 生成汇总报告
   - 整合所有分析结果

---

## 🚀 使用方法

### 方式一：一键运行（推荐）

```bash
# 在项目根目录下运行
python scripts/run_interpretability_analysis.py
```

这将自动运行所有4个分析模块，并在 `results/interpretability_analysis/` 目录生成汇总报告。

### 方式二：单独运行各个模块

```bash
# 1. 偏导数分析
python scripts/derivative_analysis.py

# 2. 敏感性分析（依赖偏导数分析结果）
python scripts/sensitivity_analysis.py

# 3. 极值分析
python scripts/extremum_analysis.py

# 4. 业务场景分析
python scripts/business_scenario.py
```

---

## 📊 输出结果结构

```
results/
├── derivative_analysis/              # 偏导数分析结果
│   ├── classification_marginal_effects.csv
│   ├── regression_marginal_effects.csv
│   └── derivative_analysis_summary.csv
│
├── sensitivity_analysis/             # 敏感性分析结果
│   ├── classification_sensitivity_ranking.csv
│   ├── regression_sensitivity_ranking.csv
│   └── sensitivity_comparison.csv
│
├── extremum_analysis/                # 极值分析结果
│   ├── classification_extremum_analysis.json
│   ├── regression_extremum_analysis.json
│   ├── classification_extremum_summary.csv
│   ├── regression_extremum_summary.csv
│   └── business_scenarios.csv
│
├── business_scenarios/               # 业务场景分析结果
│   ├── sample_project_scenarios.csv
│   ├── illustrative_case_studies.csv
│   ├── decision_framework.json
│   └── business_scenario_summary.md
│
└── interpretability_analysis/       # 汇总报告
    ├── analysis_summary.json
    └── analysis_summary.md
```

---

## 🎯 各模块详细说明

### 1. 偏导数/边际效应分析

**目的**: 回应导师要求的"对每个变量求偏导，观察每个变量对整体的影响"

**输入**:
- `results/investment_decision/experiment_results_10fold.json` (分类公式)
- `results/regression_experiment_results.json` (回归公式)
- `data/项目数据收集表v2.0.xlsx` (样本数据)

**输出表格**:
| Variable_Name | Mean_Marginal_Effect | Mean_Absolute_Effect | Positive_Share | Managerial_Interpretation |
|---------------|---------------------|----------------------|----------------|--------------------------|

**管理含义**:
- 每增加1单位变量，投资评分/利润预测变化多少
- 识别关键控制变量
- 指导项目管理重点

---

### 2. 标准化敏感性分析

**目的**: 解决变量标准化后的敏感性评估，避免传统弹性分析的问题

**核心公式**:
```
S_j = (1/n) Σ|∂f(x_i)/∂x_j|
```

**输出表格**:
| Rank | Variable_Name | Standardized_Sensitivity | Direction_Consistency | Interpretation |
|------|---------------|-------------------------|----------------------|----------------|

**业务价值**:
- 识别最敏感的影响因素
- 统一不同量纲变量的比较
- 回答"哪个变量影响最大"

---

### 3. 约束极值/阈值分析

**目的**: 回应导师要求的"求公式的极值"

**约束条件**: 使用样本变量的min-max作为可行范围

**输出场景**:
- 最大预期利润配置 (最优投资组合)
- 最小预期利润配置 (风险组合)
- 边界投资案例 (需要补充尽调)

**业务应用**:
- 识别理想项目配置
- 预警高风险组合
- 设定审批阈值

---

### 4. 业务场景试算分析

**目的**: 连接模型预测与实际决策，演示"decision use"价值

**管理指标转换**:
```python
Mc = TP - TC - P_SR      # 可管理成本空间
QBE = TC + Mc            # 盈亏平衡点
profit_margin = P_SR / TC  # 利润率
risk_buffer = Mc / TP    # 风险缓冲
```

**决策框架**:
- 阶段1: 分类筛选 (s(x) > 0.5?)
- 阶段2: 利润预测 (P_SR = ?)
- 阶段3: 管理决策 (基于Mc, QBE等指标)

**案例类型**:
- 高收益理想项目
- 边界风险项目
- 高风险项目
- 创新型项目

---

## 📚 论文应用建议

### 主文表格

**Table X. Derivative-based variable influence of symbolic equations**

| Formula | Variable | Mean Absolute Effect | Positive Share | Managerial Interpretation |
|---------|----------|---------------------|----------------|----------------------------|
| Classification | 预期利润率 | XX.XX | XX% | 利润率放大器 |
| Regression | 工程回款比例 | XX.XX | XX% | 现金流回收能力 |

**Table Y. Formula-to-control translation under project scenarios**

| Scenario | Classification Score | Predicted Profit | Manageable Cost Space | Decision Recommendation |
|----------|---------------------|------------------|----------------------|-------------------------|
| 理想项目 | 0.85 | 1200万 | 1300万 | 强烈推荐投资 |

### 附录内容

- 完整的偏导数公式推导
- 样本级敏感性统计详情
- 约束极值搜索过程
- 场景试算详细案例

---

## ⚙️ 技术特点

### 安全性保证

✅ **完全独立**: 不修改任何现有实验代码
✅ **只读操作**: 仅读取已有结果文件
✅ **无训练过程**: 纯数学计算，不调用PySR
✅ **可重复性**: 完整的流程记录

### 依赖关系

```
偏导数分析 → 敏感性分析 (依赖偏导数结果)
样本数据 → 极值分析 (使用数据范围)
样本数据 → 场景分析 (演示实际应用)
```

### 兼容性

- 兼容现有实验流程
- 不影响正在运行的实验
- 可在实验完成后运行

---

## 🔍 故障排除

### 常见问题

**Q: 提示找不到实验结果文件？**
A: 请确保已完成符号回归实验，相关结果文件存在于 `results/` 目录。

**Q: 偏导数分析失败？**
A: 检查 `experiment_results_10fold.json` 和 `regression_experiment_results.json` 是否存在。

**Q: 变量映射错误？**
A: 确保 `variable_mapping_complete.csv` 文件存在且格式正确。

---

## 📞 使用支持

如遇到问题，请检查：
1. 实验结果文件是否完整
2. 数据文件路径是否正确
3. Python环境是否安装所需依赖 (sympy, scipy, pandas)

---

## 📈 预期成果

运行完成后，你将获得：

1. ✅ **完整的偏导数分析** - 回应导师要求的边际效应分析
2. ✅ **标准化敏感性排序** - 识别关键影响变量
3. ✅ **约束极值分析** - 展示公式在不同配置下的表现
4. ✅ **业务场景案例** - 演示模型的实际应用价值
5. ✅ **论文就绪表格** - 可直接用于论文的格式化结果

这些分析结果完全满足导师关于"求极值"、"偏导数分析"和"管理解释"的要求，为论文增加了重要的解释性分析内容。
