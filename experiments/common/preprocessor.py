"""
预处理模块 - 提供fold-wise预处理接口
包含特征选择和标准化，避免数据泄漏
"""

import os
import numpy as np
import pandas as pd
import sys
from sklearn.preprocessing import StandardScaler

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import DecimalScaler_fit_transform, DecimalScaler_transform


def select_features_on_training_set(X_train, y_train, X_test, task_type='classification', threshold=0.1):
    """
    在训练集上进行特征选择，然后应用到测试集

    Args:
        X_train: 训练集特征 (样本数×特征数)
        y_train: 训练集标签
        X_test: 测试集特征 (样本数×特征数)
        task_type: 任务类型 ('classification' 或 'regression')
        threshold: 相关性阈值

    Returns:
        X_train_selected: 选择后的训练集特征 (特征数×样本数)
        X_test_selected: 选择后的测试集特征 (特征数×样本数)
        selected_indices: 被选择的特征索引
    """
    # 计算训练集特征与目标变量的相关性
    df_temp = pd.DataFrame(X_train)  # (样本数×特征数)
    correlations = abs(df_temp.corrwith(pd.Series(y_train)))

    # 根据相关性选择特征
    if task_type == 'classification':
        selected_features = correlations > threshold
    else:  # regression
        selected_features = correlations >= threshold

    # 确保至少保留1个特征
    if selected_features.sum() == 0:
        selected_indices = list(range(X_train.shape[1]))
    else:
        selected_indices = [i for i, selected in enumerate(selected_features) if selected]

    # 应用特征选择 (保持样本数×特征数格式，然后转置为特征数×样本数)
    X_train_selected = X_train[:, selected_indices].T  # (特征数×样本数)
    X_test_selected = X_test[:, selected_indices].T    # (特征数×样本数)

    return X_train_selected, X_test_selected, selected_indices


def standardize_fold(X_train, X_test, use_standard_scaler=True):
    """
    在训练fold上fit Scaler，应用到测试fold

    Args:
        X_train: 训练集特征 (特征数×样本数)
        X_test: 测试集特征 (特征数×样本数)
        use_standard_scaler: 是否使用StandardScaler（默认True，与主实验保持一致）

    Returns:
        X_train_scaled: 标准化后的训练集 (特征数×样本数)
        X_test_scaled: 标准化后的测试集 (特征数×样本数)
        scaler_params: 标准化参数
    """
    if use_standard_scaler:
        # 使用StandardScaler（与主实验保持一致）
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train.T).T  # (特征数×样本数)
        X_test_scaled = scaler.transform(X_test.T).T
        scaler_params = {'scaler_type': 'StandardScaler'}
    else:
        # 使用DecimalScaler（原始方法）
        X_train_scaled, max_val, exponent = DecimalScaler_fit_transform(X_train.T)
        X_train_scaled = X_train_scaled.T  # 转回 (特征数×样本数)
        X_test_scaled = DecimalScaler_transform(X_test.T, max_val, exponent).T
        scaler_params = {
            'max_val': float(max_val),
            'exponent': float(exponent),
            'scaler_type': 'DecimalScaler'
        }

    return X_train_scaled, X_test_scaled, scaler_params


def process_fold(X_train, y_train, X_test, task_type='classification',
                 feature_threshold=0.1, do_standardize=True, use_standard_scaler=True):
    """
    完整的fold-wise预处理流程：特征选择 + 标准化

    Args:
        X_train: 训练集特征 (样本数×特征数)
        y_train: 训练集标签
        X_test: 测试集特征 (样本数×特征数)
        task_type: 任务类型
        feature_threshold: 特征选择相关性阈值
        do_standardize: 是否进行标准化
        use_standard_scaler: 是否使用StandardScaler（默认True，与主实验保持一致）

    Returns:
        X_train_processed: 处理后的训练集 (特征数×样本数)
        X_test_processed: 处理后的测试集 (特征数×样本数)
        processing_info: 处理信息字典
    """
    processing_info = {}

    # 1. 特征选择（在训练集上进行）
    X_train_selected, X_test_selected, selected_indices = select_features_on_training_set(
        X_train, y_train, X_test, task_type=task_type, threshold=feature_threshold
    )
    processing_info['selected_features'] = len(selected_indices)
    processing_info['selected_indices'] = selected_indices

    if not do_standardize:
        return X_train_selected, X_test_selected, processing_info

    # 2. 标准化（在训练集上fit，应用到测试集）
    X_train_scaled, X_test_scaled, scaler_params = standardize_fold(
        X_train_selected, X_test_selected, use_standard_scaler=use_standard_scaler
    )
    processing_info['scaler_params'] = scaler_params

    return X_train_scaled, X_test_scaled, processing_info
