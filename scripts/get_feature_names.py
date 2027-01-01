#!/usr/bin/env python3
"""获取实际特征名称"""

import pandas as pd
import numpy as np
from src.data_preprocessing import load_and_preprocess_data

# 加载数据
X, y, df, config = load_and_preprocess_data(dataset_name='investment_decision')

print(f"特征数量: {X.shape[1]}")
print("特征名称:")

# 读取原始配置
from config.datasets_config import DATASETS
investment_config = DATASETS['investment_decision']

# 获取实际的特征名称
original_cols = list(investment_config['columns'].keys())
target_col = investment_config['target_column']
feature_cols = [col for col in original_cols if col != target_col]

print("原始特征:", len(feature_cols))
for i, col in enumerate(feature_cols):
    print(f"{i}: {col}")

# 输出简化后的特征名称
simplified_names = {
    '去化期间物业管理费（万元）': '物业费',
    '去化期间利息支出或沉没（万元）': '利息支出', 
    '当期商铺对外每月租金（万元）': '商铺租金',
    '直接回流款项（万元）': '直接回流',
    '预期利润额（万元）': '预期利润',
    '实收款项预估现金现值（万元）': '实收现值',
    '平均自销售价（元/㎡）': '平均售价'
}

print("\n实际特征映射:")
for original, simplified in simplified_names.items():
    print(f"{original} -> {simplified}")