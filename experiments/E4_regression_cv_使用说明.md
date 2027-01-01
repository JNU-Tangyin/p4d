# E4 回归交叉验证实验使用说明

## 功能概述

E4_regression_cv.py 为回归任务提供了完整的交叉验证框架，支持：

- ✅ 10-fold 交叉验证
- ✅ LOOCV (留一交叉验证)
- ✅ Fold-wise 特征选择
- ✅ Fold-wise 标准化（避免数据泄漏）
- ✅ 数据增强支持
- ✅ 对比报告生成

## 快速开始

### ⭐ 推荐方式：通过 main.py 运行

**所有回归实验统一从 main.py 启动**

```bash
# 10-fold 交叉验证
python main.py --task_type regression --cv_method 10fold

# LOOCV（注意：71个样本需要较长时间）
python main.py --task_type regression --cv_method loocv

# 使用数据增强
python main.py --task_type regression --cv_method 10fold --augmentation

# 使用简单分割（原有方法）
python main.py --task_type regression --cv_method simple

# 生成对比报告（需要先运行多个实验）
python main.py --task_type regression --generate_report
```

### 方式2：直接运行 E4_regression_cv.py（用于高级调试）

```bash
# 进入experiments目录
cd experiments

# 10-fold交叉验证（默认）
python E4_regression_cv.py --cv_method 10fold

# LOOCV
python E4_regression_cv.py --cv_method loocv

# 使用数据增强
python E4_regression_cv.py --cv_method 10fold --augmentation

# 自定义参数
python E4_regression_cv.py --cv_method 10fold --seed 123 --iterations 150 --feature_threshold 0.2

# 禁用特征选择
python E4_regression_cv.py --cv_method 10fold --no_feature_selection

# 生成对比报告
python E4_regression_cv.py --generate_report
```

## 参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `--cv_method` | str | 10fold | 交叉验证方法：10fold 或 loocv |
| `--seed` | int | 42 | 随机种子 |
| `--iterations` | int | 100 | PySR 迭代次数 |
| `--feature_threshold` | float | 0.1 | 特征选择相关性阈值 |
| `--no_feature_selection` | flag | False | 禁用特征选择 |
| `--augmentation` | flag | False | 启用数据增强 |
| `--generate_report` | flag | False | 生成对比报告（需要先运行多个实验） |

## 实验流程对比

### 旧方法（Simple Split）
```
数据集 (71个样本)
    ↓
80/20 分割 (训练57 / 测试14)
    ↓
全局标准化（有数据泄漏风险）→ ❌
    ↓
训练模型
    ↓
单次评估
```

### 新方法（10-fold CV）
```
数据集 (71个样本)
    ↓
10-fold 划分
    ↓
┌─────────────────────┐
│ Fold 1: 训练63 / 测试7  │
│   ├─ Fold-wise 特征选择 │
│   ├─ Fold-wise 标准化  │ ✅ 无数据泄漏
│   ├─ 训练模型          │
│   └─ 评估              │
├─────────────────────┤
│ Fold 2: ...          │
│ ...                  │
│ Fold 10: ...         │
└─────────────────────┘
    ↓
汇总统计 (mean ± std)
```

## 生成对比报告

运行多个实验后，可以生成对比报告：

```bash
# ⭐ 推荐方式：通过 main.py

# 1. 运行多个实验（示例）
python main.py --task_type regression --cv_method 10fold --seed 42
python main.py --task_type regression --cv_method 10fold --seed 42 --augmentation
python main.py --task_type regression --cv_method loocv --seed 42

# 2. 生成对比报告和图表
python main.py --task_type regression --generate_report
```

或者直接运行 E4_regression_cv.py：

```bash
# 1. 运行多个实验（示例）
cd experiments
python E4_regression_cv.py --cv_method 10fold --seed 42
python E4_regression_cv.py --cv_method 10fold --seed 42 --augmentation
python E4_regression_cv.py --cv_method loocv --seed 42

# 2. 生成对比报告和图表
python E4_regression_cv.py --generate_report
```

生成的文件：
- `results/investment_decision/regression_cv/regression_cv_comparison_report.md` - 详细对比报告
- `results/investment_decision/regression_cv/regression_cv_comparison.png` - 可视化对比图

## 输出文件

### 实验结果文件
- 位置：`results/investment_decision/regression_cv/`
- 文件名格式：`regression_cv_results_{cv_method}_{timestamp}.json`
- 包含内容：
  - 所有 fold 的详细结果
  - 汇总统计（mean ± std）
  - 表达式分布
  - 训练集和测试集指标

### 对比报告
- Markdown 报告：汇总表格、详细分析、结论建议
- 可视化图表：R²、RMSE、MAE 对比 + 综合雷达图

## 代码示例

### 在 Python 脚本中使用

```python
from experiments.E4_regression_cv import run_regression_cv_experiment

# 运行 10-fold CV
results = run_regression_cv_experiment(
    cv_method='10fold',
    random_state=42,
    niterations=100,
    do_feature_selection=True,
    feature_threshold=0.1,
    augmentation=False
)

# 访问结果
summary = results['summary']
print(f"R²: {summary['test_r2']['mean']:.4f} ± {summary['test_r2']['std']:.4f}")
print(f"RMSE: {summary['test_rmse']['mean']:.2f} ± {summary['test_rmse']['std']:.2f}")
```

## 与分类任务的对比

| 特性 | 分类任务 | 回归任务（新增） |
|------|----------|------------------|
| CV 方法 | 10-fold StratifiedKFold | 10-fold KFold / LOOCV |
| 特征选择 | ✅ Fold-wise | ✅ Fold-wise |
| 标准化 | ✅ Fold-wise | ✅ Fold-wise |
| 数据增强 | ✅ Gaussian Copula | ✅ Gaussian Copula |
| 失败fold处理 | ✅ 自动跳过 | ✅ 自动跳过 |
| 汇总统计 | ✅ mean ± std | ✅ mean ± std |

## 常见问题

### Q: LOOCV 需要运行多久？
A: 71个样本需要训练71个模型，大约需要 10-20 分钟。

### Q: 如何选择 CV 方法？
A:
- **10-fold CV**：推荐，平衡计算效率和评估可靠性
- **LOOCV**：小样本数据集（<100个样本）的最佳选择
- **Simple Split**：快速测试，但结果不够可靠

### Q: 特征选择阈值如何设置？
A:
- **0.1**：保留更多特征（推荐用于小样本）
- **0.3**：中等过滤（平衡性能和复杂度）
- **0.5**：严格过滤（可能导致特征过少）

## 技术细节

### Fold-wise 预处理
```python
# 每个fold内部独立进行预处理，避免数据泄漏
for fold_idx, (train_idx, test_idx) in enumerate(cv_splitter.split(X, y)):
    # 1. 分割数据
    X_train, X_test = X[train_idx], X[test_idx]

    # 2. 特征选择（仅基于训练集）
    X_train_selected, X_test_selected, selected_indices = select_features_on_training_set(
        X_train, y_train, X_test, task_type='regression', threshold=0.1
    )

    # 3. 标准化（fit训练集，transform测试集）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_selected)
    X_test_scaled = scaler.transform(X_test_selected)

    # 4. 训练和评估
    # ...
```

### 结果汇总
```python
summary = {
    'test_r2': {
        'mean': 0.85,
        'std': 0.08,
        'median': 0.86,
        'min': 0.72,
        'max': 0.94,
        'values': [0.85, 0.92, ...]  # 所有fold的值
    },
    'test_rmse': { ... },
    'test_mae': { ... },
    'train_r2': { ... },
    ...
}
```

## 版本兼容性

- ✅ 完全向后兼容，不影响现有代码
- ✅ 保留原有的 `scripts/regression_experiment.py`
- ✅ main.py 默认使用 simple split，需显式指定 CV 方法

## 下一步

1. 运行完整的实验
2. 生成对比报告
3. 分析结果，选择最佳 CV 方法
4. 将最佳方法应用于其他数据集

---

**文档版本**: 1.0
**最后更新**: 2026-06-29
**维护者**: E4_regression_cv.py
