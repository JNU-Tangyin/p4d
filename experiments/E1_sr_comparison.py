"""
E1: SR方法对比实验
对比PhySO、PySR、gplearn在P4D分类任务上的10折CV性能
"""

import os
import sys
import numpy as np
import pandas as pd

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from experiments.common import (
    load_dataset, get_fixed_cv_split, save_cv_splits, load_cv_splits,
    process_fold, evaluate_classification, find_optimal_threshold_custom,
    Timer, aggregate_fold_results
)


class SRMethodAdapter:
    """
    符号回归方法适配器
    统一PhySO、PySR、gplearn三种方法的接口
    """

    def __init__(self, method='physo', seed=42, epochs=15):
        """
        初始化SR方法

        Args:
            method: 'physo', 'pysr', 或 'gplearn'
            seed: 随机种子
            epochs: 训练轮数（仅PhySO使用）
        """
        self.method = method
        self.seed = seed
        self.epochs = epochs
        self.model = None
        self.expression = None

        if method == 'physo':
            from src.symbolic_regression import SymbolicRegressionModel
            self.model = SymbolicRegressionModel(seed=seed)
            print(f"[SRAdapter] PhySO initialized (seed={seed})")

        elif method == 'pysr':
            from pysr import PySRRegressor
            self.model = PySRRegressor(
                niterations=100,
                populations=15,
                random_state=seed,
                deterministic=True,
                parallelism='serial',
                unary_operators=["sin", "cos", "exp", "log", "sqrt"],
                binary_operators=["+", "-", "*", "/"],
                elementwise_loss="loss(x, y) = (x - y)^2"
            )
            print(f"[SRAdapter] PySR initialized (seed={seed})")

        elif method == 'gplearn':
            from gplearn.genetic import SymbolicClassifier
            self.model = SymbolicClassifier(
                population_size=5000,
                generations=50,
                random_state=seed,
                function_set=('add', 'sub', 'mul', 'div', 'sqrt', 'log', 'sin', 'cos'),
                max_samples=0.9  # 避免过拟合
            )
            print(f"[SRAdapter] gplearn initialized (seed={seed})")

        else:
            raise ValueError(f"Unknown method: {method}")

    def fit(self, X_train, y_train, X_names=None, y_name="y"):
        """
        训练SR模型

        Args:
            X_train: 训练特征 (特征数×样本数) - PhySO格式
            y_train: 训练标签
            X_names: 特征名称列表
            y_name: 目标变量名称

        Returns:
            expression: 学习到的表达式
        """
        if X_names is None:
            X_names = [f'X{i}' for i in range(X_train.shape[0])]

        if self.method == 'physo':
            # PhySO直接使用(特征×样本)格式
            self.expression = self.model.fit(
                X_train, y_train,
                X_names=X_names,
                y_name=y_name,
                epochs=self.epochs,
                parallel_mode=False
            )
            return self.expression

        elif self.method in ['pysr', 'gplearn']:
            # PySR和gplearn需要(样本×特征)格式
            X_train_transposed = X_train.T

            if self.method == 'pysr':
                # PySR回归（输出连续值）
                self.model.fit(X_train_transposed, y_train)
                self.expression = str(self.model.get_best())
            else:
                # gplearn分类（直接输出类别）
                self.model.fit(X_train_transposed, y_train)
                self.expression = str(self.model._program)

            return self.expression

    def predict_proba(self, X_test):
        """
        预测概率值

        Args:
            X_test: 测试特征 (特征数×样本数)

        Returns:
            y_pred_proba: 预测概率值
        """
        if self.method == 'physo':
            # PhySO直接使用(特征×样本)格式
            return self.model.predict(X_test)

        elif self.method == 'pysr':
            # PySR需要(样本×特征)格式
            X_test_transposed = X_test.T
            y_pred = self.model.predict(X_test_transposed)

            # 将连续输出转换为概率（使用sigmoid）
            y_pred_proba = 1 / (1 + np.exp(-y_pred))
            return y_pred_proba

        elif self.method == 'gplearn':
            # gplearn需要(样本×特征)格式
            X_test_transposed = X_test.T
            y_pred_proba = self.model.predict_proba(X_test_transposed)[:, 1]
            return y_pred_proba

    def get_expression(self):
        """获取学习到的表达式"""
        if self.method == 'physo':
            best_expr_info = self.model.get_best_expression()
            return str(best_expr_info['clean_expression'])
        elif self.method == 'pysr':
            # PySR: 提取最佳表达式的字符串形式
            best_program = self.model.get_best()
            if best_program is not None:
                # 提取sympy格式的表达式
                sympy_expr = self.model.sympy()
                return str(sympy_expr)
            else:
                return "No expression found"
        else:
            return self.expression


def run_single_method_comparison(method='physo', seed=42, epochs=15,
                                  n_folds=10, feature_threshold=0.1, augmentation=False):
    """
    运行单个SR方法的10-fold CV对比实验

    Args:
        method: SR方法名称
        seed: 随机种子
        epochs: 训练轮数（PhySO）
        n_folds: 折数
        feature_threshold: 特征选择阈值
        augmentation: 是否启用数据增强（仅分类任务有效，默认False）

    Returns:
        results_df: fold级结果DataFrame
        all_predictions: 样本级预测列表
    """
    print(f"\n{'='*70}")
    print(f"E1: SR Method Comparison - {method.upper()}")
    print(f"{'='*70}")

    # 1. 加载数据
    X, y, config = load_dataset('investment_decision', task_type='classification', augmentation=augmentation)
    original_feature_names = [col for col in pd.read_excel('data/项目数据收集表v2.0.xlsx', header=2).columns
                             if col != '是否应投资该项目' and col != '预期利润额（万元）'][:X.shape[1]]

    # 2. 获取或加载固定CV划分（增广版本使用单独的CV划分）
    suffix = '_augmented' if augmentation else ''
    cv_path = f'outputs/cv_splits_seed42{suffix}.json'

    if os.path.exists(cv_path):
        cv_splits = load_cv_splits(cv_path)
        print(f"[E1] 已加载固定CV划分: {cv_path}")
    else:
        # 从config中获取groups（如果存在）
        groups = config.get('groups', None)
        if groups is not None:
            print(f"[E1] 使用StratifiedGroupKFold防止group-level泄漏")
            print(f"[E1] Groups: {len(groups)} 样本, {len(np.unique(groups))} 组")
        else:
            print(f"[E1] 使用StratifiedKFold（无数据增强）")
        cv_splits = get_fixed_cv_split(X, y, n_folds=n_folds, random_state=42, groups=groups)
        save_cv_splits(cv_splits, cv_path)
        print(f"[E1] 已创建新CV划分: {cv_path}")

    # 3. 10-fold CV
    fold_results = []
    all_predictions = []  # 用于E5 Policy Regret

    for fold_idx in range(n_folds):
        fold_name = f'fold_{fold_idx}'
        print(f"\n[Method: {method}] Fold {fold_idx + 1}/{n_folds}")

        # 获取fold划分
        train_idx = cv_splits[fold_name]['train']
        test_idx = cv_splits[fold_name]['test']

        X_train_fold, X_test_fold = X[train_idx], X[test_idx]
        y_train_fold, y_test_fold = y[train_idx], y[test_idx]

        # Fold-wise预处理
        X_train_processed, X_test_processed, process_info = process_fold(
            X_train_fold, y_train_fold, X_test_fold,
            task_type='classification',
            feature_threshold=feature_threshold,
            do_standardize=True
        )
        print(f"  预处理完成: 选择了{process_info['selected_features']}个特征")

        # 创建特征名称
        selected_indices = process_info['selected_indices']
        X_names = [f'X{i}' for i in range(len(selected_indices))]

        # 训练SR模型
        print(f"  训练{method}模型...")
        try:
            model = SRMethodAdapter(method=method, seed=seed, epochs=epochs)
            expression = model.fit(X_train_processed, y_train_fold, X_names=X_names)
            clean_expr = model.get_expression()
            print(f"  表达式: {clean_expr}")

            # 预测
            y_train_pred = model.predict_proba(X_train_processed)
            y_test_pred = model.predict_proba(X_test_processed)

            # 处理NaN/Inf
            y_test_pred = np.nan_to_num(y_test_pred, nan=0.5, posinf=1.0, neginf=0.0)
            y_test_pred = np.clip(y_test_pred, 0.0, 1.0)

            # F1阈值选择
            f1_threshold, f1_train_metrics = find_optimal_threshold_custom(
                y_train_fold, y_train_pred, method='f1'
            )
            print(f"  F1最优阈值: {f1_threshold:.4f}")

            # 测试集评估
            test_metrics = evaluate_classification(y_test_fold, y_test_pred, threshold=f1_threshold)

            # 记录结果
            fold_result = {
                'method': method,
                'fold': fold_idx,
                'seed': seed,
                'expression': clean_expr,
                'threshold': f1_threshold,
                'selected_features': process_info['selected_features'],
                'accuracy': test_metrics['accuracy'],
                'precision': test_metrics['precision'],
                'recall': test_metrics['recall'],
                'f1_score': test_metrics['f1_score'],
                'auc_score': test_metrics['auc_score'],
                'ks_score': test_metrics['ks_score']
            }
            fold_results.append(fold_result)

            print(f"  测试集结果: F1={test_metrics['f1_score']:.4f}, AUC={test_metrics['auc_score']:.4f}")

            # 保存样本级预测（用于E5）
            for sample_i, (true_label, pred_score) in enumerate(zip(y_test_fold, y_test_pred)):
                all_predictions.append({
                    'experiment': 'E1',
                    'model': method,
                    'seed': seed,
                    'fold': fold_idx,
                    'sample_id': test_idx[sample_i],
                    'y_true': int(true_label),
                    'score': float(pred_score),
                    'threshold': f1_threshold,
                    'y_pred': int(pred_score >= f1_threshold)
                })

        except Exception as e:
            print(f"  [ERROR] Fold {fold_idx}失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 4. 保存结果
    results_df = pd.DataFrame(fold_results)

    # 保存fold级结果
    suffix = '_augmented' if augmentation else ''
    output_path = f'outputs/E1_{method}_results{suffix}.csv'
    results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[E1] Fold级结果已保存: {output_path}")

    # 保存样本级预测（避免重复累积）
    predictions_df = pd.DataFrame(all_predictions)
    suffix = '_augmented' if augmentation else ''
    predictions_path = f'outputs/classification_predictions{suffix}.csv'

    # 先清理该实验的旧数据，避免重复累积（精确去重：experiment + model + seed）
    if os.path.exists(predictions_path):
        existing_df = pd.read_csv(predictions_path)
        # 删除相同experiment+model+seed的旧数据
        mask = ~((existing_df['experiment'] == 'E1') &
                (existing_df['model'] == method) &
                (existing_df['seed'] == seed))
        filtered_df = existing_df[mask]
        # 保存过滤后的数据
        filtered_df.to_csv(predictions_path, index=False, encoding='utf-8-sig')
        # 追加新数据（无header）
        predictions_df.to_csv(predictions_path, mode='a', header=False, index=False, encoding='utf-8-sig')
    else:
        predictions_df.to_csv(predictions_path, index=False, encoding='utf-8-sig')
    print(f"[E1] 样本级预测已保存: {predictions_path}")

    return results_df, all_predictions


def main():
    """主函数：运行所有三种方法的对比实验"""
    import argparse

    parser = argparse.ArgumentParser(description='E1: SR Method Comparison')
    parser.add_argument('--method', type=str, default='all',
                       choices=['physo', 'pysr', 'gplearn', 'all'],
                       help='SR method to compare')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--epochs', type=int, default=15, help='Training epochs for PhySO')
    parser.add_argument('--n_folds', type=int, default=10, help='Number of folds')
    parser.add_argument('--augmentation', action='store_true',
                       help='Enable data augmentation (classification only)')

    args = parser.parse_args()

    methods_to_run = ['physo', 'pysr', 'gplearn'] if args.method == 'all' else [args.method]

    all_results = []

    for method in methods_to_run:
        try:
            results_df, _ = run_single_method_comparison(
                method=method,
                seed=args.seed,
                epochs=args.epochs,
                n_folds=args.n_folds,
                augmentation=args.augmentation
            )
            all_results.append(results_df)

        except Exception as e:
            print(f"[ERROR] {method}实验失败: {e}")
            import traceback
            traceback.print_exc()

    # 合并所有方法的结果
    if all_results:
        combined_df = pd.concat(all_results, ignore_index=True)

        # 保存合并结果
        suffix = '_augmented' if args.augmentation else ''
        combined_path = f'outputs/sr_method_comparison{suffix}.csv'
        combined_df.to_csv(combined_path, index=False, encoding='utf-8-sig')
        print(f"\n[E1] 合并结果已保存: {combined_path}")

        # 生成汇总统计
        summary = aggregate_fold_results(combined_path, group_by='method')
        print("\n[E1] 汇总统计:")
        print(summary)


if __name__ == "__main__":
    main()
