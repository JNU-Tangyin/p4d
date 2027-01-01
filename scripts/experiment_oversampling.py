#!/usr/bin/env python3
"""
补充实验：10-fold CV with RandomOverSampler
在每个 training fold 内做增广，test fold 保持原始数据
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import pathlib
from sklearn.model_selection import StratifiedKFold
from imblearn.over_sampling import RandomOverSampler

PROJECT_ROOT = pathlib.Path(__file__).parent.parent.absolute()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))

from src.data_preprocessing import load_and_preprocess_data
from src.symbolic_regression import SymbolicRegressionModel
from src.evaluation import ModelEvaluator
from utils.seed_utils import set_global_seed

def select_features_on_training_set(X_train, y_train, X_test, task_type='classification', threshold=0.1):
    """在训练集上进行特征选择"""
    import pandas as pd
    df_temp = pd.DataFrame(X_train)
    correlations = abs(df_temp.corrwith(pd.Series(y_train)))

    if task_type == 'classification':
        selected_features = correlations > threshold
    else:
        selected_features = correlations >= threshold

    if selected_features.sum() == 0:
        selected_indices = list(range(X_train.shape[1]))
    else:
        selected_indices = [i for i, selected in enumerate(selected_features) if selected]

    X_train_selected = X_train[:, selected_indices].T
    X_test_selected = X_test[:, selected_indices].T

    return X_train_selected, X_test_selected, selected_indices

def CustomDecimalScaler_fit_transform(data):
    """在训练数据上fit并transform"""
    data = np.array(data, dtype=float)
    max_val = np.max(np.abs(data))
    if max_val == 0:
        max_val = 1.0
    exponent = np.ceil(np.log10(max_val + 1e-10))
    norm_data = data / (10 ** max(exponent, -2))
    norm_data = np.clip(norm_data, -1.0, 1.0)
    return norm_data, max_val, exponent

def CustomDecimalScaler_transform(data, max_val, exponent):
    """使用训练数据的参数transform"""
    data = np.array(data, dtype=float)
    norm_data = data / (10 ** max(exponent, -2))
    norm_data = np.clip(norm_data, -1.0, 1.0)
    return norm_data

def run_oversampling_experiment(dataset_name='investment_decision', random_state=0, epochs=20, n_folds=10, test_single_fold=None):
    """
    运行带RandomOverSampler的10-fold交叉验证

    Args:
        test_single_fold: 如果指定，只运行该fold进行测试；否则运行全部10-fold
    """
    print("="*80)
    print("补充实验: 10-fold CV with RandomOverSampler (Training Fold Only)")
    print("="*80)

    # 设置随机种子
    set_global_seed(random_state)

    # 加载预处理后的数据
    X, y, df, config = load_and_preprocess_data(
        dataset_name=dataset_name,
        task_type='classification',
        do_feature_selection=False
    )

    y = y.flatten()
    target_column = config.get('target_column', '是否应投资该项目')
    original_feature_names = [col for col in df.columns if col != target_column]

    print(f"\n[数据集信息]")
    print(f"  样本数: {X.shape[0]}")
    print(f"  特征数: {X.shape[1]}")
    print(f"  类别分布: 类别0={(y==0).sum()}, 类别1={(y==1).sum()}")

    # 10-fold stratified split
    skfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    # 存储结果
    all_fold_results = []
    all_train_metrics = []
    all_test_metrics = []

    # 决定运行哪些fold
    if test_single_fold is not None:
        fold_indices = [test_single_fold - 1]  # 转换为0-based
        print(f"\n[测试模式] 只运行 Fold {test_single_fold}")
    else:
        fold_indices = range(n_folds)
        print(f"\n[完整模式] 运行全部 {n_folds} folds")

    for fold_idx, (train_idx, test_idx) in enumerate(skfold.split(X, y)):
        if fold_idx not in fold_indices:
            continue

        fold_num = fold_idx + 1
        print(f"\n{'='*80}")
        print(f"Fold {fold_num}/{n_folds}")
        print(f"{'='*80}")

        # 分割数据
        X_train_fold, X_test_fold = X[train_idx], X[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]

        # 显示原始类别分布
        print(f"[原始分布] Train: 类别0={(y_train_fold==0).sum()}, 类别1={(y_train_fold==1).sum()}")
        print(f"[原始分布] Test:  类别0={(y_test_fold==0).sum()}, 类别1={(y_test_fold==1).sum()}")

        # ========== 步骤1: Feature Selection (training fold only) ==========
        print(f"[步骤1] Feature Selection (threshold=0.1)...")
        X_train_selected, X_test_selected, selected_indices = select_features_on_training_set(
            X_train_fold, y_train_fold, X_test_fold,
            task_type='classification', threshold=0.1
        )
        print(f"  选择了 {len(selected_indices)}/{X_train_fold.shape[1]} 个特征")

        # 创建变量映射
        feature_mapping = {}
        for new_idx, orig_idx in enumerate(selected_indices):
            x_name = f'X{new_idx}'
            orig_feature_name = original_feature_names[orig_idx] if orig_idx < len(original_feature_names) else f'Unknown_{orig_idx}'
            feature_mapping[x_name] = {
                'original_index': int(orig_idx),
                'feature_name': orig_feature_name
            }

        # ========== 步骤2: RandomOverSampler (training fold only) ==========
        print(f"[步骤2] RandomOverSampler (training fold only)...")
        ros = RandomOverSampler(sampling_strategy='auto', random_state=0)
        X_train_ros, y_train_ros = ros.fit_resample(X_train_selected.T, y_train_fold)
        X_train_ros = X_train_ros.T  # 转回 (特征数×样本数)

        print(f"[过采样后] Train: 类别0={(y_train_ros==0).sum()}, 类别1={(y_train_ros==1).sum()}")

        # ========== 步骤3: DecimalScaler (在oversampled training fold上fit) ==========
        print(f"[步骤3] DecimalScaler (fit on oversampled training fold)...")
        X_train_scaled, max_val, exponent = CustomDecimalScaler_fit_transform(X_train_ros)

        # 用训练fold的scaler参数transform test fold
        X_test_scaled = CustomDecimalScaler_transform(X_test_selected.T, max_val, exponent)

        # ========== 步骤4: 训练PhySO ==========
        print(f"[步骤4] 训练PhySO...")
        try:
            model_seed = random_state + fold_num
            model = SymbolicRegressionModel(seed=model_seed)

            X_names = [f'X{i}' for i in range(X_train_scaled.shape[0])]

            expression = model.fit(
                X_train_scaled, y_train_ros,
                X_names=X_names,
                y_name="y",
                epochs=epochs,
                parallel_mode=False
            )

            best_expr_info = model.get_best_expression()

            # ========== 步骤5: 评估 ==========
            evaluator = ModelEvaluator(task_type='classification')

            # 训练集评估（在oversampled数据上）
            y_train_pred = model.predict(X_train_scaled)
            train_metrics = evaluator.evaluate(y_train_ros, y_train_pred)

            # 测试集评估（在原始test fold上）
            y_test_pred = model.predict(X_test_scaled)
            test_metrics = evaluator.evaluate(y_test_fold, y_test_pred)

            # 判断是否成功
            is_success = test_metrics['f1_score'] > 0

            print(f"[结果] Fold {fold_num}: {'成功' if is_success else '失败'}")
            print(f"  表达式: {best_expr_info['clean_expression']}")
            print(f"  测试集: F1={test_metrics['f1_score']:.4f}, Acc={test_metrics['accuracy']:.4f}")

            all_fold_results.append({
                'fold_id': fold_num,
                'success': is_success,
                'train_original_dist': {0: int((y_train_fold==0).sum()), 1: int((y_train_fold==1).sum())},
                'train_oversampled_dist': {0: int((y_train_ros==0).sum()), 1: int((y_train_ros==1).sum())},
                'test_dist': {0: int((y_test_fold==0).sum()), 1: int((y_test_fold==1).sum())},
                'expression': str(best_expr_info['clean_expression']),
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'feature_mapping': feature_mapping
            })

            all_train_metrics.append(train_metrics)
            all_test_metrics.append(test_metrics)

        except Exception as e:
            print(f"[ERROR] Fold {fold_num} 失败: {e}")
            all_fold_results.append({
                'fold_id': fold_num,
                'success': False,
                'error': str(e),
                'train_original_dist': {0: int((y_train_fold==0).sum()), 1: int((y_train_fold==1).sum())},
                'train_oversampled_dist': {},
                'test_dist': {0: int((y_test_fold==0).sum()), 1: int((y_test_fold==1).sum())},
                'expression': 'N/A',
                'train_metrics': {},
                'test_metrics': {'f1_score': 0, 'accuracy': 0, 'precision': 0, 'recall': 0, 'auc_score': 0, 'ks_score': 0},
                'feature_mapping': {}
            })

    # 保存结果
    save_results(all_fold_results, dataset_name, n_folds)

    # 打印汇总
    print_summary(all_fold_results, all_test_metrics)

    return all_fold_results, all_test_metrics

def save_results(all_fold_results, dataset_name, n_folds):
    """保存结果到JSON"""
    results_dir = f'results/{dataset_name}'
    os.makedirs(results_dir, exist_ok=True)

    # 序列化结果
    def serialize_metric(value):
        if isinstance(value, (int, float, np.number)):
            return float(value)
        elif isinstance(value, (list, tuple, np.ndarray)):
            return [float(x) if isinstance(x, (int, float, np.number)) else x for x in value]
        elif isinstance(value, dict):
            return {k: serialize_metric(v) for k, v in value.items()}
        else:
            return str(value)

    fold_results_serialized = []
    for result in all_fold_results:
        fold_results_serialized.append({
            'fold_id': result['fold_id'],
            'success': result['success'],
            'train_original_dist': result['train_original_dist'],
            'train_oversampled_dist': result['train_oversampled_dist'],
            'test_dist': result['test_dist'],
            'expression': result['expression'],
            'train_metrics': {k: serialize_metric(v) for k, v in result.get('train_metrics', {}).items()},
            'test_metrics': {k: serialize_metric(v) for k, v in result.get('test_metrics', {}).items()},
            'feature_mapping': result.get('feature_mapping', {})
        })

    # 计算汇总统计
    successful_folds = [r for r in all_fold_results if r['success']]
    failed_folds = [r for r in all_fold_results if not r['success']]

    metric_keys = ['f1_score', 'precision', 'recall', 'accuracy', 'auc_score', 'ks_score']
    summary_stats = {}
    for key in metric_keys:
        values = [r['test_metrics'][key] for r in successful_folds if key in r['test_metrics']]
        if values:
            summary_stats[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'count': len(values)
            }

    results = {
        'experiment_type': '10-fold_CV_with_RandomOverSampler',
        'total_folds': n_folds,
        'successful_folds': len(successful_folds),
        'failed_folds': len(failed_folds),
        'failed_fold_ids': [r['fold_id'] for r in failed_folds],
        'summary_statistics': serialize_metric(summary_stats),
        'all_fold_results': fold_results_serialized
    }

    output_path = f'{results_dir}/experiment_results_10fold_oversampling.json'
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n[保存] 结果已保存到: {output_path}")

def print_summary(all_fold_results, all_test_metrics):
    """打印汇总结果"""
    print("\n" + "="*80)
    print("汇总结果")
    print("="*80)

    successful_folds = [r for r in all_fold_results if r['success']]
    failed_folds = [r for r in all_fold_results if not r['success']]

    print(f"\n成功 folds: {len(successful_folds)}/10")
    print(f"失败 folds: {len(failed_folds)}/10")
    if failed_folds:
        print(f"失败fold编号: {[r['fold_id'] for r in failed_folds]}")

    if successful_folds:
        metric_keys = ['f1_score', 'precision', 'recall', 'accuracy', 'auc_score', 'ks_score']

        print(f"\n基于 {len(successful_folds)} 个成功fold的指标:")
        print(f"{'指标':<15} {'平均值':<12} {'标准差':<12}")
        print("-"*40)

        for key in metric_keys:
            values = [r['test_metrics'][key] for r in successful_folds if key in r['test_metrics']]
            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                print(f"{key:<15} {mean_val:<12.4f} {std_val:<12.4f}")

    print("\n" + "="*80)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='补充实验: RandomOverSampler')
    parser.add_argument('--test-fold', type=int, default=None,
                       help='只测试指定的fold (1-10)，不指定则运行全部')
    parser.add_argument('--epochs', type=int, default=3,
                       help='训练epochs数（测试用，默认3）')

    args = parser.parse_args()

    try:
        results, test_metrics = run_oversampling_experiment(
            dataset_name='investment_decision',
            random_state=0,
            epochs=args.epochs,
            n_folds=10,
            test_single_fold=args.test_fold
        )

        print("\n[完成] 实验完成！")

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
