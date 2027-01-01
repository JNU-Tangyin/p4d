"""
评估指标模块 - 提供统一的分类评估指标和阈值选择功能
封装src/evaluation.py的功能
"""

import os
import sys
import numpy as np

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from src.evaluation import ModelEvaluator, find_optimal_threshold


def evaluate_classification(y_true, y_pred_proba, threshold=0.5):
    """
    评估分类任务性能

    Args:
        y_true: 真实标签
        y_pred_proba: 预测概率值
        threshold: 分类阈值

    Returns:
        metrics: 评估指标字典
    """
    evaluator = ModelEvaluator(task_type='classification', threshold=threshold)
    metrics = evaluator.evaluate(y_true, y_pred_proba)

    return metrics


def find_optimal_threshold_custom(y_true, y_pred_proba, method='f1'):
    """
    寻找最优分类阈值

    Args:
        y_true: 真实标签
        y_pred_proba: 预测概率值
        method: 'f1' (最大化F1) 或 'youden' (Youden's J统计量)

    Returns:
        optimal_threshold: 最优阈值
        metrics_at_threshold: 该阈值下的指标
    """
    optimal_threshold, metrics_at_threshold = find_optimal_threshold(
        y_true, y_pred_proba, method=method
    )

    return optimal_threshold, metrics_at_threshold


def compute_confusion_matrix(y_true, y_pred_binary):
    """
    计算混淆矩阵

    Args:
        y_true: 真实标签
        y_pred_binary: 二值化预测标签

    Returns:
        confusion_dict: {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}
    """
    y_true = np.array(y_true).flatten()
    y_pred_binary = np.array(y_pred_binary).flatten()

    tp = np.sum((y_true == 1) & (y_pred_binary == 1))
    tn = np.sum((y_true == 0) & (y_pred_binary == 0))
    fp = np.sum((y_true == 0) & (y_pred_binary == 1))
    fn = np.sum((y_true == 1) & (y_pred_binary == 0))

    return {
        'tp': int(tp),
        'tn': int(tn),
        'fp': int(fp),
        'fn': int(fn)
    }


def aggregate_fold_results(csv_path):
    """
    从fold级结果计算汇总统计（mean±std）

    Args:
        csv_path: CSV文件路径

    Returns:
        summary_df: 汇总统计DataFrame
    """
    import pandas as pd

    df = pd.read_csv(csv_path)

    # 获取数值型列（排除fold列）
    metric_cols = [col for col in df.columns if col not in ['method', 'fold', 'seed', 'expression', 'notes']]

    # 按method分组计算mean±std
    if 'method' in df.columns:
        summary = df.groupby('method')[metric_cols].agg(['mean', 'std'])
        return summary
    elif 'seed' in df.columns:
        summary = df.groupby('seed')[metric_cols].agg(['mean', 'std'])
        return summary
    else:
        return df[metric_cols].agg(['mean', 'std'])
