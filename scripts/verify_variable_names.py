#!/usr/bin/env python3
"""验算哪组变量名是正确的"""

import pandas as pd
import numpy as np
import sys
import pathlib
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = pathlib.Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))

from src.data_preprocessing import load_and_preprocess_data

# 读取原始Excel数据
df_raw = pd.read_excel('data/项目数据收集表v2.0.xlsx', header=2)
target_col = '是否应投资该项目'
y_raw = df_raw[target_col].values
feature_cols_raw = [col for col in df_raw.columns if col != target_col]

print('='*80)
print('验算哪组变量名是正确的')
print('方法: 用两组变量名分别计算表达式，看哪个能正确分类')
print('='*80)
print()

# 方案1: CSV文件中的变量名
csv_names = {
    15: '预期质量保证金（万元）',
    18: '抵房类型',
    19: '抵房时点'
}

# 方案2: 原始Excel中的变量名
excel_names = {
    15: '经营杠杆率（%）',
    18: '去年时长（月）',
    19: '平均净利润（万元/月）'
}

print('[方案1] CSV文件显示:')
print(f'  X15: {csv_names[15]}')
print(f'  X18: {csv_names[18]}')
print(f'  X19: {csv_names[19]}')
print()

print('[方案2] 原始Excel数据:')
print(f'  X15: {excel_names[15]}')
print(f'  X18: {excel_names[18]}')
print(f'  X19: {excel_names[19]}')
print()

# 检查这两组变量名是否在原始数据中存在
print('[检查] 变量名是否存在于原始Excel:')
for idx in [15, 18, 19]:
    csv_exists = csv_names[idx] in feature_cols_raw
    excel_exists = excel_names[idx] in feature_cols_raw
    print(f'  X{idx}:')
    print(f'    CSV名 "{csv_names[idx]}": {"存在" if csv_exists else "不存在"}')
    print(f'    Excel名 "{excel_names[idx]}": {"存在" if excel_exists else "不存在"}')
    if excel_exists:
        actual_col = feature_cols_raw[idx]
        print(f'    实际X{idx}对应的列名: "{actual_col}"')

print()

# 获取真实的变量索引
print('[真相] 查看X15, X18, X19在原始数据中实际对应的列:')
for idx in [15, 18, 19]:
    if idx < len(feature_cols_raw):
        actual_name = feature_cols_raw[idx]
        values = df_raw[actual_name].head(3).values
        print(f'  X{idx} -> "{actual_name}"')
        print(f'    前3个值: {values}')

print()

# 现在用当前项目的预处理流程加载数据
print('='*80)
print('使用当前项目的预处理流程加载X数据，并查看对应的原始列')
print('='*80)

X_processed, y_processed, df_processed, config = load_and_preprocess_data(
    dataset_name='investment_decision',
    task_type='classification',
    do_feature_selection=False
)

feature_cols_processed = [col for col in df_processed.columns if col != target_col]

print()
print('[对比] 处理后数据 vs 原始数据:')
print(f'  处理后特征数: {X_processed.shape[1]}')
print(f'  原始特征数: {len(feature_cols_raw)}')
print()

# 查看处理后X[15], X[18], X[19] 对应原始数据的哪一列
print('[验证] 取前3个样本对比原始数据和处理后数据:')
for i in range(3):
    print(f'\n样本{i+1}:')
    print(f'  X_processed[15]={X_processed[i, 15]:.6f}, X_processed[18]={X_processed[i, 18]:.6f}, X_processed[19]={X_processed[i, 19]:.6f}')

    # 尝试在原始数据中找到匹配的列
    for j in [15, 18, 19]:
        if j < len(feature_cols_raw):
            col_name = feature_cols_raw[j]
            raw_val = df_raw[col_name].iloc[i]
            # 检查是否经过某种变换能得到processed的值
            if abs(raw_val - X_processed[i, j]) < 0.01 or abs(raw_val/100 - X_processed[i, j]) < 0.01:
                print(f'    X{j}匹配原始列"{col_name}": 原始值={raw_val:.6f}')
                break

print()
print('='*80)
print('[结论] 根据特征索引X15, X18, X19:')
for idx in [15, 18, 19]:
    if idx < len(feature_cols_raw):
        actual_name = feature_cols_raw[idx]
        print(f'  X{idx} = {actual_name}')
print('='*80)
