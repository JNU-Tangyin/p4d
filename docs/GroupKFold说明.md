# GroupKFold 数据增强防泄漏说明

## 背景问题

原始数据有71个项目，通过Gaussian Copula数据增强后扩展到710个样本（每个原始项目→10个样本：1原始+9增强）。

### 错误的做法：直接使用普通KFold
```python
# ❌ 错误：同一项目的样本可能被分到训练集和测试集
X = (710, 26)  # 增强后的数据
KFold(n_splits=10).split(X, y)

# Fold 1 可能的划分：
# - 训练集：包含项目0的6个样本（3原始+3增强）
# - 测试集：包含项目0的4个样本（1原始+3增强）
# → 数据泄漏！
```

### 正确的做法：使用GroupKFold
```python
# ✅ 正确：同一项目的所有样本都在同一fold
groups = [0,0,0,0,0,0,0,0,0,0,  # 项目0的10个样本
          1,1,1,1,1,1,1,1,1,1,  # 项目1的10个样本
          ...
          70,70,70,70,70,70,70,70,70,70]  # 项目70的10个样本

GroupKFold(n_splits=10).split(X, y, groups)

# Fold 1 划分：
# - 训练集：项目8-70的630个样本
# - 测试集：项目0-7的80个样本
# → 无数据泄漏！
```

---

## 实现细节

### 1. 数据增强时生成groups标签

**文件**: `src/data_preprocessing.py`

```python
# 分类任务
original_indices = [0, 1, 2, ..., 70]  # 71个原始样本的索引
groups_augmented = [0,0,0, 1,1,1, ...]  # 增强样本对应的原始索引
groups = np.concatenate([original_indices, groups_augmented])
# groups = [0,1,2,...,70, 0,0,0, 1,1,1, ...] (710个)

# 回归任务
# 同样的逻辑
```

### 2. 交叉验证时使用groups

**分类任务** (`main.py`):
```python
X, y, df, config, groups = load_and_preprocess_data(
    augmentation=True,
    return_groups=True  # 返回group标签
)

group_kfold = GroupKFold(n_splits=10)
for train_idx, test_idx in group_kfold.split(X, y, groups):
    # 验证没有group重叠
    assert len(np.intersect1d(groups[train_idx], groups[test_idx])) == 0
```

**回归任务** (`experiments/E4_regression_cv.py`):
```python
X, y, _, _, groups = load_and_preprocess_data(
    augmentation=augmentation,
    return_groups=True
)

if use_group_kfold:
    cv_splitter = GroupKFold(n_splits=10)
    split_iterator = cv_splitter.split(X, y, groups)
else:
    cv_splitter = KFold(n_splits=10)
    split_iterator = cv_splitter.split(X, y)
```

---

## 诊断信息

### 分类任务输出示例
```
[诊断 R1F1] 训练集类别分布:
  类别 0: 461 个样本
  类别 1: 169 个样本
[诊断 R1F1] 测试集类别分布:
  类别 0: 40 个样本
  类别 1: 40 个样本
[诊断 R1F1] Group分布:
  训练集: 63 个原始项目
  测试集: 8 个原始项目
  Group重叠: 0 个 (应为0)  ← 验证通过！
```

### 回归任务输出示例
```
--- Fold 1/10 ---
  训练集: 639 样本, 测试集: 71 样本
  Group分布: 训练集63个原始项目, 测试集8个原始项目
  Group重叠: 0 个 (应为0)  ← 验证通过！
```

---

## 运行方式

### 分类任务（自动使用GroupKFold）
```bash
python main.py --task_type classification
# 默认启用GroupKFold，无需额外参数
```

### 回归任务（默认启用GroupKFold）
```bash
python main.py --task_type regression --cv_method 10fold
# 默认启用GroupKFold，无需额外参数
```

### 禁用GroupKFold（不推荐）
```bash
# 回归任务可以禁用（用于对比实验）
python E4_regression_cv.py --cv_method 10fold  # 默认启用
# 修改代码中的 use_group_kfold=False 参数
```

---

## 验证方法

### 自动验证
代码中有自动验证逻辑：
```python
# 分类任务
assert len(np.intersect1d(train_groups, test_groups)) == 0, \
    "ERROR: 训练集和测试集存在相同的group！数据泄漏！"

# 回归任务
if group_overlap > 0:
    print(f"  [WARNING] 检测到Group重叠！可能存在数据泄漏！")
```

### 手动验证
检查每个fold的group分布：
```python
import numpy as np

# 检查fold 1
train_groups = groups[train_idx]
test_groups = groups[test_idx]

print(f"训练集唯一groups: {np.unique(train_groups)}")
print(f"测试集唯一groups: {np.unique(test_groups)}")
print(f"Group重叠: {np.intersect1d(train_groups, test_groups)}")
```

---

## 效果对比

### 使用普通KFold（错误）
```
Fold 1: 训练639个，测试71个
  - 项目0: 训练6个，测试4个 ← 数据泄漏！
  - 项目1: 训练7个，测试3个 ← 数据泄漏！
  ...
```

### 使用GroupKFold（正确）
```
Fold 1: 训练639个，测试71个
  - 项目0-7: 全部在测试集（8个原始项目×10=80个样本，但部分项目样本数不同）
  - 项目8-70: 全部在训练集（63个原始项目×10=630个样本）
  - Group重叠: 0 ← 无数据泄漏！
```

---

## 常见问题

### Q: 为什么分类任务自动使用GroupKFold？
A: 因为分类任务默认启用数据增强（augmentation=True），必须使用GroupKFold防止数据泄漏。

### Q: 回归任务如何控制GroupKFold？
A: 默认启用，可以通过修改代码中的`use_group_kfold`参数来禁用（不推荐）。

### Q: LOOCV需要使用GroupKFold吗？
A: 不需要。LOOCV每个样本本身就是一组，不存在数据泄漏问题。

### Q: 如何验证GroupKFold是否生效？
A: 查看输出中的"Group重叠"是否为0。如果为0，说明GroupKFold正确工作。

---

## 技术细节

### groups标签格式
```
前71个: [0, 1, 2, ..., 70]        # 原始样本
后639个: [0,0,0, 1,1,1, ...]     # 增强样本
总共: 710个group标签
```

### GroupKFold划分原理
```python
# 71个groups，10-fold
# 每个fold约7个groups作为测试集
# Fold 1: 测试groups=[0,1,2,3,4,5,6]
# Fold 2: 测试groups=[7,8,9,10,11,13,14]
# ...
```

---

**版本**: 1.0
**最后更新**: 2026-06-29
**相关文件**:
- `src/data_preprocessing.py`
- `main.py`
- `experiments/E4_regression_cv.py`
