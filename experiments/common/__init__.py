"""
公共模块 - 提供统一的数据加载、预处理、评估和结果格式化功能
"""

from .data_loader import load_dataset, get_fixed_cv_split, save_cv_splits, load_cv_splits
from .preprocessor import process_fold
from .metrics import evaluate_classification, find_optimal_threshold_custom, compute_confusion_matrix
from .timer import Timer, measure_inference_time
from .results_formatter import convert_to_unified_csv, aggregate_fold_results

# 向后兼容的别名
find_optimal_threshold = find_optimal_threshold_custom

__all__ = [
    'load_dataset',
    'get_fixed_cv_split',
    'save_cv_splits',
    'load_cv_splits',
    'process_fold',
    'evaluate_classification',
    'find_optimal_threshold_custom',
    'find_optimal_threshold',  # 别名
    'compute_confusion_matrix',
    'Timer',
    'measure_inference_time',
    'convert_to_unified_csv',
    'aggregate_fold_results'
]
