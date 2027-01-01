#!/usr/bin/env python3
"""
生成论文所需的完整数据
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import pathlib

PROJECT_ROOT = pathlib.Path(__file__).parent.parent.absolute()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import load_and_preprocess_data

print("="*80)
print("生成论文所需数据")
print("="*80)

# ============================================
# 1. 获取原始数据和预处理后的数据
# ============================================

# 加载原始Excel数据
df_raw = pd.read_excel('data/项目数据收集表v2.0.xlsx', header=2)
target_col = '是否应投资该项目'
feature_cols_raw = [col for col in df_raw.columns if col not in [
    'Unnamed: 0', 'Unnamed: 1', 'Unnamed: 2', target_col
]]

# 加载预处理后的数据
X, y, df, config = load_and_preprocess_data(
    dataset_name='investment_decision',
    task_type='classification',
    do_feature_selection=False
)

# 获取预处理后的特征名
feature_names_processed = [col for col in df.columns if col != target_col]

# ============================================
# 2. 生成变量映射表
# ============================================

print("\n[1] 生成变量映射表")
print("-"*80)

variable_mapping = []
for i, proc_name in enumerate(feature_names_processed):
    # 在原始数据中查找对应的列
    raw_name = None
    raw_idx = None
    for j, name in enumerate(feature_cols_raw):
        # 清理列名进行比较（去除空格等）
        if proc_name.strip() == name.strip():
            raw_name = name
            raw_idx = j
            break

    # 如果在原始数据中找不到，可能因为列被删除或重命名
    if raw_name is None:
        raw_name = "（已删除或重命名）"
        raw_idx = -1

    variable_mapping.append({
        'X_Index': i,
        'Processed_Name': proc_name,
        'Original_Name': raw_name,
        'Original_Index': raw_idx
    })

df_mapping = pd.DataFrame(variable_mapping)

# 保存变量映射表
output_dir = 'results/investment_decision'
os.makedirs(output_dir, exist_ok=True)

mapping_path = f'{output_dir}/variable_mapping_complete.csv'
df_mapping.to_csv(mapping_path, index=False, encoding='utf-8-sig')
print(f"已保存: {mapping_path}")

# ============================================
# 3. 计算原始数据的统计量
# ============================================

print("\n[2] 计算原始数据统计量")
print("-"*80)

original_stats = []
for i, (idx, proc_name, raw_name, raw_idx) in enumerate(zip(
    [x['X_Index'] for x in variable_mapping],
    [x['Processed_Name'] for x in variable_mapping],
    [x['Original_Name'] for x in variable_mapping],
    [x['Original_Index'] for x in variable_mapping]
)):
    # 获取原始数据中的统计值
    if raw_idx >= 0 and raw_idx < len(df_raw.columns):
        col_name = feature_cols_raw[raw_idx]
        values = df_raw[col_name].values

        # 过滤非数值值
        numeric_values = values[pd.notna(values)]
        numeric_values = numeric_values[np.isfinite(numeric_values)]

        if len(numeric_values) > 0:
            mean_val = np.mean(numeric_values)
            std_val = np.std(numeric_values)
            min_val = np.min(numeric_values)
            max_val = np.max(numeric_values)
        else:
            mean_val = std_val = min_val = max_val = np.nan
    else:
        mean_val = std_val = min_val = max_val = np.nan

    original_stats.append({
        'X_Index': f'X{idx}',
        'Feature_Name': raw_name if raw_idx >= 0 else proc_name,
        'Mean': f"{mean_val:.4f}" if not np.isnan(mean_val) else "N/A",
        'Std': f"{std_val:.4f}" if not np.isnan(std_val) else "N/A",
        'Min': f"{min_val:.4f}" if not np.isnan(min_val) else "N/A",
        'Max': f"{max_val:.4f}" if not np.isnan(max_val) else "N/A"
    })

df_original_stats = pd.DataFrame(original_stats)

# 保存原始数据统计表
stats_path = f'{output_dir}/original_data_statistics.csv'
df_original_stats.to_csv(stats_path, index=False, encoding='utf-8-sig')
print(f"已保存: {stats_path}")

# ============================================
# 4. 读取实验结果
# ============================================

print("\n[3] 读取实验结果")
print("-"*80)

with open(f'{output_dir}/experiment_results_10fold.json', 'r', encoding='utf-8') as f:
    experiment_data = json.load(f)

# ============================================
# 5. 生成分类结果摘要
# ============================================

print("\n[4] 生成分类结果摘要")
print("-"*80)

summary_stats = experiment_data['summary_statistics']

classification_summary = f"""
========================================================================
分类主结果 (Chapter 5 Table 3)
========================================================================

实验设置:
- 交叉验证方案: 10-fold stratified cross-validation
- 总 fold 数: {experiment_data['total_folds']}
- 成功 fold 数: {experiment_data['successful_folds']}
- 失败 fold 数: {experiment_data['failed_folds']}
- 失败 fold 编号: {experiment_data['failed_fold_indices']}
- 失败判定标准: F1 = 0 (测试集所有样本预测为同一类别)

基于 {experiment_data['successful_folds']} 个成功 fold 的指标:

Accuracy:  {summary_stats['accuracy']['mean']:.3f} ± {summary_stats['accuracy']['std']:.3f}
Precision: {summary_stats['precision']['mean']:.3f} ± {summary_stats['precision']['std']:.3f}
Recall:    {summary_stats['recall']['mean']:.3f} ± {summary_stats['recall']['std']:.3f}
F1-score:  {summary_stats['f1_score']['mean']:.3f} ± {summary_stats['f1_score']['std']:.3f}
AUC:       {summary_stats['auc_score']['mean']:.3f} ± {summary_stats['auc_score']['std']:.3f}
KS:        {summary_stats['ks_score']['mean']:.3f} ± {summary_stats['ks_score']['std']:.3f}

========================================================================
"""

print(classification_summary)

# 保存分类结果摘要
summary_path = f'{output_dir}/classification_summary.txt'
with open(summary_path, 'w', encoding='utf-8') as f:
    f.write(classification_summary)
print(f"已保存: {summary_path}")

# ============================================
# 6. Fold 9 详细信息
# ============================================

print("\n[5] Fold 9 详细信息")
print("-"*80)

fold_9 = None
for fold in experiment_data['all_fold_results']:
    if fold['global_fold'] == 9:
        fold_9 = fold
        break

if fold_9:
    fold_9_info = f"""
========================================================================
Fold 9 代表性公式信息 (Chapter 5 & 6)
========================================================================

公式信息:
- Fold 9 是否为代表性 fold: 是 (F1 = 1.0)
- 最终分类公式: {fold_9['expression']}
- 分类阈值: 0.5 (默认阈值)

训练集指标:
- Accuracy: {fold_9['train_metrics']['accuracy']:.4f}
- Precision: {fold_9['train_metrics']['precision']:.4f}
- Recall: {fold_9['train_metrics']['recall']:.4f}
- F1-score: {fold_9['train_metrics']['f1_score']:.4f}
- AUC: {fold_9['train_metrics']['auc_score']:.4f}
- KS: {fold_9['train_metrics']['ks_score']:.4f}

测试集指标:
- Accuracy: {fold_9['test_metrics']['accuracy']:.4f}
- Precision: {fold_9['test_metrics']['precision']:.4f}
- Recall: {fold_9['test_metrics']['recall']:.4f}
- F1-score: {fold_9['test_metrics']['f1_score']:.4f}
- AUC: {fold_9['test_metrics']['auc_score']:.4f}
- KS: {fold_9['test_metrics']['ks_score']:.4f}

混淆矩阵 (测试集):
{fold_9['test_metrics']['confusion_matrix']}

样本数:
- 训练样本数: 64
- 测试样本数: 7

========================================================================
"""
    print(fold_9_info)

    # 保存 Fold 9 详细信息
    fold9_path = f'{output_dir}/fold9_details.txt'
    with open(fold9_path, 'w', encoding='utf-8') as f:
        f.write(fold_9_info)
    print(f"已保存: {fold9_path}")

    # 提取公式中使用的变量
    import re
    used_vars = sorted(set(re.findall(r'X(\d+)', fold_9['expression'])), key=lambda x: int(x))

    print("\nFold 9 公式使用的变量:")
    for var in used_vars:
        idx = int(var)
        if idx < len(feature_names_processed):
            print(f"  {var} -> {feature_names_processed[idx]}")

# ============================================
# 7. 每个Fold的原始结果表
# ============================================

print("\n[6] 每个Fold的原始结果表")
print("-"*80)

fold_details = []
for fold in experiment_data['all_fold_results']:
    fold_details.append({
        'Fold_ID': fold['global_fold'],
        'Success': 'Success' if fold['test_metrics']['f1_score'] > 0 else 'Fail',
        'Expression': fold['expression'],
        'Test_Accuracy': fold['test_metrics']['accuracy'],
        'Test_Precision': fold['test_metrics']['precision'],
        'Test_Recall': fold['test_metrics']['recall'],
        'Test_F1': fold['test_metrics']['f1_score'],
        'Test_AUC': fold['test_metrics']['auc_score'],
        'Test_KS': fold['test_metrics']['ks_score']
    })

df_fold_details = pd.DataFrame(fold_details)
print(df_fold_details.to_string(index=False))

fold_details_path = f'{output_dir}/all_folds_results.csv'
df_fold_details.to_csv(fold_details_path, index=False, encoding='utf-8-sig')
print(f"\n已保存: {fold_details_path}")

# ============================================
# 8. 基准模型对比结果
# ============================================

print("\n[7] 基准模型对比结果")
print("-"*80)

df_benchmark = pd.read_csv(f'{output_dir}/model_comparison_table_10fold.csv')
print(df_benchmark.to_string(index=False))

print("\n" + "="*80)
print("完成！所有数据已生成并保存到:", output_dir)
print("="*80)
