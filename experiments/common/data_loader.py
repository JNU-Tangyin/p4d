"""
数据加载和CV划分管理模块
提供统一的数据加载和固定CV划分功能，确保所有实验使用相同的数据划分
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import sys

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import load_and_preprocess_data


def load_dataset(dataset_name='investment_decision', target_column=None, task_type='classification', augmentation=False):
    """
    统一数据加载接口

    Args:
        dataset_name: 数据集名称
        target_column: 目标列名（可选）
        task_type: 任务类型 ('classification' 或 'regression')
        augmentation: 是否启用数据增强（仅分类任务有效，默认False）

    Returns:
        X: 特征数据 (样本数×特征数)
        y: 目标变量
        config: 数据集配置
    """
    # 加载数据（不进行全局标准化，将在fold内部进行）
    # 回归任务始终需要groups（用于GroupKFold）
    # 分类任务在augmentation时也需要返回groups（用于StratifiedGroupKFold防止数据泄漏）
    return_groups = (task_type == 'regression') or (task_type == 'classification' and augmentation)

    if return_groups:
        X, y, df, config, groups = load_and_preprocess_data(
            dataset_name=dataset_name,
            target_column=target_column,
            task_type=task_type,
            do_feature_selection=False,  # 特征选择在fold内部进行
            apply_scaling=False,  # 标准化在fold内部进行
            augmentation=augmentation,  # 数据增强（全局级别，与主实验对齐）
            return_groups=True  # 返回groups用于GroupKFold
        )
        config['groups'] = groups  # 将groups添加到config中
    else:
        X, y, df, config = load_and_preprocess_data(
            dataset_name=dataset_name,
            target_column=target_column,
            task_type=task_type,
            do_feature_selection=False,  # 特征选择在fold内部进行
            apply_scaling=False,  # 标准化在fold内部进行
            augmentation=augmentation  # 数据增强（全局级别，与主实验对齐）
        )

    print(f"[DataLoader] 数据集加载完成: X={X.shape}, y={y.shape}")
    if augmentation:
        print(f"[DataLoader] 数据增强已启用")
        if 'groups' in config:
            print(f"[DataLoader] Group标签已包含在config中: {len(config['groups'])} 个标签")
    return X, y, config


def get_fixed_cv_split(X, y, n_folds=10, random_state=42, groups=None):
    """
    生成固定的CV划分，确保所有实验使用相同的fold划分

    Args:
        X: 特征数据 (样本数×特征数)
        y: 目标变量
        n_folds: 折数
        random_state: 随机种子
        groups: (可选) group标签数组，用于GroupKFold，确保同一原始项目的增强样本不被分到不同fold

    Returns:
        fold_indices: dict，键为fold_0到fold_9，值为{'train': train_indices, 'test': test_indices}
    """
    print(f"[DataLoader] 生成固定CV划分: n_folds={n_folds}, random_state={random_state}")

    if groups is not None:
        # 使用GroupKFold防止数据泄漏
        from sklearn.model_selection import GroupKFold
        print(f"[DataLoader] 使用GroupKFold（groups: {len(groups)} 样本, {len(np.unique(groups))} 组）")
        gkf = GroupKFold(n_splits=n_folds)

        fold_indices = {}
        for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
            fold_indices[f'fold_{fold_idx}'] = {
                'train': train_idx.tolist(),
                'test': test_idx.tolist()
            }
            # 验证无重叠
            train_groups = set(groups[train_idx])
            test_groups = set(groups[test_idx])
            overlap = train_groups & test_groups
            status = "[OK]" if len(overlap) == 0 else "[FAILED]"
            print(f"  Fold {fold_idx}: train={len(train_idx)}, test={len(test_idx)} {status}")
    else:
        # 使用StratifiedKFold保持类别比例
        print(f"[DataLoader] 使用StratifiedKFold")
        skfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

        fold_indices = {}
        for fold_idx, (train_idx, test_idx) in enumerate(skfold.split(X, y)):
            fold_indices[f'fold_{fold_idx}'] = {
                'train': train_idx.tolist(),
                'test': test_idx.tolist()
            }
            print(f"  Fold {fold_idx}: train={len(train_idx)}, test={len(test_idx)}")

    return fold_indices


def save_cv_splits(fold_indices, save_path='outputs/cv_splits_seed42.json'):
    """
    保存CV划分到文件

    Args:
        fold_indices: CV划分字典
        save_path: 保存路径
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(fold_indices, f, indent=2)

    print(f"[DataLoader] CV划分已保存: {save_path}")


def load_cv_splits(load_path='outputs/cv_splits_seed42.json'):
    """
    从文件加载CV划分

    Args:
        load_path: 加载路径

    Returns:
        fold_indices: CV划分字典
    """
    with open(load_path, 'r', encoding='utf-8') as f:
        fold_indices = json.load(f)

    # 将列表转换回numpy数组
    for fold_name in fold_indices:
        fold_indices[fold_name]['train'] = np.array(fold_indices[fold_name]['train'])
        fold_indices[fold_name]['test'] = np.array(fold_indices[fold_name]['test'])

    print(f"[DataLoader] CV划分已加载: {load_path}")
    return fold_indices
