#!/usr/bin/env python3
"""
独立运行回归任务的数据增广 (71 -> 710)，并把增广后的 DataFrame 保存到磁盘。

不修改 src/data_preprocessing.py 源代码，只调用现有的 load_and_preprocess_data 函数。

输出文件:
    results/temp_augmented_data_regression.xlsx        # 增广后完整数据 (710 行)
    results/temp_augmented_groups_regression.npy       # group 标签 (0-70)
    results/temp_augmented_data_regression_meta.json   # 元信息 (样本数、特征列等)
"""

import os
import sys
import json
import pathlib
import numpy as np
import pandas as pd

# 设置工作目录
PROJECT_ROOT = pathlib.Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_preprocessing import load_and_preprocess_data


def main():
    print("=" * 70)
    print("[步骤1] 调用 load_and_preprocess_data 运行回归任务 Gaussian Copula 增广")
    print("=" * 70)

    # 调用现有函数（不修改源代码），关闭标准化和特征选择，拿到最原始的增广后 DataFrame
    result = load_and_preprocess_data(
        dataset_name='investment_decision_regression',
        target_column='预期利润额（万元）',
        task_type='regression',
        do_feature_selection=False,
        apply_scaling=False,
        augmentation=True,
        return_groups=True,
    )

    # 兼容 (X, y, df, config, groups) 和 (X, y, df, config) 两种返回
    if len(result) == 5:
        X, y, df, config, groups = result
    else:
        X, y, df, config = result
        groups = np.arange(len(df))

    print("\n" + "=" * 70)
    print("[步骤2] 增广结果概览")
    print("=" * 70)
    print(f"X shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"df shape: {df.shape}")
    print(f"groups shape: {groups.shape}, 唯一 group 数: {len(np.unique(groups))}")
    print(f"df 列名: {list(df.columns)}")

    # 校验样本数
    n_total = len(df)
    n_expected = 710
    if n_total != n_expected:
        print(f"[WARNING] 增广后样本数 {n_total} 不等于预期 {n_expected}")

    # 校验 group 数
    n_groups = len(np.unique(groups))
    if n_groups != 71:
        print(f"[WARNING] 唯一 group 数 {n_groups} 不等于 71")

    print("\n[步骤3] 保存到磁盘")
    results_dir = PROJECT_ROOT / 'results'
    results_dir.mkdir(exist_ok=True)

    # 1. 保存增广后完整 DataFrame (xlsx)
    xlsx_path = results_dir / 'temp_augmented_data_regression.xlsx'
    df.to_excel(xlsx_path, index=False)
    print(f"[OK] 增广数据已保存: {xlsx_path}")

    # 2. 保存 group 标签 (npy)
    groups_path = results_dir / 'temp_augmented_groups_regression.npy'
    np.save(groups_path, np.asarray(groups))
    print(f"[OK] group 标签已保存: {groups_path}")

    # 3. 保存元信息 (json)
    meta = {
        'dataset_name': 'investment_decision_regression',
        'target_column': '预期利润额（万元）',
        'task_type': 'regression',
        'augmentation_method': 'GaussianCopula (gcimpute)',
        'n_total_samples': int(n_total),
        'n_original_samples': 71,
        'n_augmented_samples': int(n_total) - 71,
        'n_groups': int(n_groups),
        'feature_columns': [c for c in df.columns if c != '预期利润额（万元）'],
        'target_column_in_df': '预期利润额（万元）' in df.columns,
        'df_shape': list(df.shape),
    }
    meta_path = results_dir / 'temp_augmented_data_regression_meta.json'
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"[OK] 元信息已保存: {meta_path}")

    print("\n" + "=" * 70)
    print("[完成] 回归任务增广数据已全部保存")
    print("=" * 70)


if __name__ == '__main__':
    main()
