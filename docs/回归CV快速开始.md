# 回归交叉验证 - 快速开始

## 🚀 一键运行

### 运行实验
```bash
# 10-fold交叉验证 + 数据增强（默认配置，推荐）
python main.py --task_type regression

# 禁用数据增强（不推荐）
python main.py --task_type regression --no-augmentation

# LOOCV（需要较长时间）
python main.py --task_type regression --cv_method loocv

# 简单分割（原有方法）
python main.py --task_type regression --cv_method simple
```

### 生成对比报告
```bash
# 先运行多个实验，然后：
python main.py --task_type regression --generate_report
```

---

## 📊 主要改进

| 特性 | 之前 | 现在 |
|------|------|------|
| 数据分割 | 80/20 单次 | 10-fold CV / LOOCV |
| 标准化 | 全局（泄漏风险） | Fold-wise ✅ |
| 特征选择 | 无 | Fold-wise ✅ |
| 结果可靠性 | 单次 | mean ± std ✅ |

---

## 📁 输出文件

**实验结果**: `results/investment_decision/regression_cv/regression_cv_results_{method}_{timestamp}.json`

**对比报告**: `results/investment_decision/regression_cv/regression_cv_comparison_report.md`

**对比图表**: `results/investment_decision/regression_cv/regression_cv_comparison.png`

---

## 🔧 参数说明

```bash
python main.py --task_type regression [参数]

--cv_method        # 10fold（默认）, simple, loocv
--augmentation     # 启用数据增强（默认已启用）
--no-augmentation  # 禁用数据增强
--epochs           # PySR迭代次数（默认20）
--seed             # 随机种子（默认42）
--generate_report  # 生成对比报告
```

---

## 📖 详细文档

完整使用指南: `experiments/E4_regression_cv_使用说明.md`

---

## ⚡ 完整示例

```bash
# 1. 运行实验（默认：10-fold GroupKFold + 数据增强）
python main.py --task_type regression

# 其他配置
python main.py --task_type regression --no-augmentation  # 禁用增强
python main.py --task_type regression --cv_method loocv   # LOOCV

# 2. 生成对比报告和图表
python main.py --task_type regression --generate_report

# 3. 查看结果
# 报告: results/investment_decision/regression_cv/regression_cv_comparison_report.md
# 图表: results/investment_decision/regression_cv/regression_cv_comparison.png
```

---

**提示**: 回归实验现在统一从 `main.py` 启动，与分类任务保持一致！
