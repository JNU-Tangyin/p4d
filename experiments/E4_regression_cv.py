#!/usr/bin/env python3
"""
E4: 回归任务交叉验证实验
支持10-fold CV和LOOCV，使用Fold-wise特征选择和标准化
"""

import os
import sys
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.model_selection import KFold, LeaveOneOut, GroupKFold
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import load_and_preprocess_data
from src.evaluation import get_regression_metrics
from experiments.E1_sr_comparison import SRMethodAdapter


def select_features_on_training_set(X_train, y_train, X_test, task_type='regression', threshold=0.1):
    """
    在训练集上进行特征选择，然后应用到测试集

    Args:
        X_train: 训练集特征 (samples x features)
        y_train: 训练集标签
        X_test: 测试集特征 (samples x features)
        task_type: 任务类型
        threshold: 相关性阈值

    Returns:
        X_train_selected: 选择后的训练集特征 (samples x features)
        X_test_selected: 选择后的测试集特征 (samples x features)
        selected_indices: 被选择的特征索引
    """
    # 计算训练集特征与目标变量的相关性
    df_temp = pd.DataFrame(X_train)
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

    # 应用特征选择
    X_train_selected = X_train[:, selected_indices]
    X_test_selected = X_test[:, selected_indices]

    return X_train_selected, X_test_selected, selected_indices


def run_regression_cv_experiment(
    cv_method='10fold',
    random_state=42,
    niterations=100,
    do_feature_selection=True,
    feature_threshold=0.1,
    augmentation=False,
    dataset_name='investment_decision',
    target_column='预期利润额（万元）',
    use_group_kfold=True
):
    """
    运行回归任务交叉验证实验

    Args:
        cv_method: CV方法，支持 '10fold' 或 'loocv'
        random_state: 随机种子
        niterations: PySR迭代次数
        do_feature_selection: 是否进行特征选择
        feature_threshold: 特征选择相关性阈值
        augmentation: 是否使用数据增强
        dataset_name: 数据集名称
        target_column: 目标列名称
        use_group_kfold: 是否使用GroupKFold（默认True，防止数据泄漏）

    Returns:
        cv_results: 包含所有fold结果和汇总统计的字典
    """
    print(f"\n{'='*70}")
    print("E4: 回归任务交叉验证实验")
    print(f"{'='*70}")
    print(f"CV方法: {cv_method.upper()}")
    print(f"随机种子: {random_state}")
    print(f"迭代次数: {niterations}")
    print(f"特征选择: {'是' if do_feature_selection else '否'} (阈值={feature_threshold})")
    print(f"数据增强参数: {augmentation} (类型: {type(augmentation).__name__})")
    print(f"GroupKFold: {'是' if use_group_kfold else '否'}")
    print(f"{'='*70}\n")

    # 1. 加载数据（不进行全局标准化）
    print("[步骤1] 加载数据...")
    X, y, df, _, groups = load_and_preprocess_data(
        dataset_name=dataset_name,
        target_column=target_column,
        task_type='regression',
        apply_scaling=False,
        augmentation=augmentation,
        return_groups=True  # 返回group标签
    )

    print(f"数据加载完成: X={X.shape}, y={y.shape}")
    print(f"目标变量范围: {y.min():.2f} - {y.max():.2f}")

    # ========== 数据增强验证 ==========
    n_unique_groups = len(np.unique(groups))
    samples_per_group = len(X) // n_unique_groups

    print(f"\n{'='*70}")
    print("数据增强验证")
    print(f"{'='*70}")
    print(f"总样本数: {len(X)} 个")
    print(f"原始项目数: {n_unique_groups} 个")
    print(f"每个项目平均: {samples_per_group} 个样本")

    if augmentation:
        if samples_per_group == 10:
            print(f"✅ 数据增强成功：每个原始项目 → 10个样本（1原始+9增强）")
            print(f"   项目0的样本索引: {np.where(groups == 0)[0][:10]}")
        else:
            print(f"❌ 数据增强可能未生效：每个项目{samples_per_group}个样本 (预期10个)")
    else:
        if samples_per_group == 1:
            print(f"✅ 无增强模式：使用原始样本（每个项目1个样本）")
        else:
            print(f"⚠️ 无增强模式异常：每个项目{samples_per_group}个样本")

    print(f"Group标签总数: {len(groups)} 个")
    print(f"{'='*70}\n")

    # 2. 设置CV划分器
    print(f"\n[步骤2] 设置{cv_method.upper()}交叉验证...")
    if cv_method == '10fold':
        if use_group_kfold:
            cv_splitter = GroupKFold(n_splits=10)
            print(f"  使用GroupKFold（防止数据泄漏）")
        else:
            cv_splitter = KFold(n_splits=10, shuffle=True, random_state=random_state)
            print(f"  使用普通KFold（可能存在数据泄漏）")
        n_folds = 10
    elif cv_method == 'loocv':
        # LOOCV不需要GroupKFold（每个样本本身就是一组）
        cv_splitter = LeaveOneOut()
        print(f"  使用LeaveOneOut")
        n_folds = len(X)
    else:
        raise ValueError(f"不支持的CV方法: {cv_method}")

    print(f"CV设置完成: {n_folds} folds")

    # 3. 运行交叉验证
    print(f"\n[步骤3] 运行{n_folds}-fold交叉验证...")
    fold_results = []

    # 根据CV类型选择split方式
    if use_group_kfold and cv_method == '10fold':
        split_iterator = cv_splitter.split(X, y, groups)
    else:
        split_iterator = cv_splitter.split(X, y)

    for fold_idx, (train_idx, test_idx) in enumerate(split_iterator):
        fold_id = fold_idx + 1
        print(f"\n--- Fold {fold_id}/{n_folds} ---")

        try:
            # 3.1 数据分割
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            print(f"  训练集: {len(y_train)} 样本, 测试集: {len(y_test)} 样本")

            # Group分布诊断
            train_groups = groups[train_idx]
            test_groups = groups[test_idx]
            unique_train_groups = len(np.unique(train_groups))
            unique_test_groups = len(np.unique(test_groups))
            print(f"  Group分布: 训练集{unique_train_groups}个原始项目, 测试集{unique_test_groups}个原始项目")

            # 验证没有group重叠（仅当使用GroupKFold时）
            if use_group_kfold and cv_method == '10fold':
                group_overlap = len(np.intersect1d(train_groups, test_groups))
                print(f"  Group重叠: {group_overlap} 个 (应为0)")
                if group_overlap > 0:
                    print(f"  [WARNING] 检测到Group重叠！可能存在数据泄漏！")

            # 3.2 Fold-wise特征选择
            if do_feature_selection:
                X_train_selected, X_test_selected, selected_indices = select_features_on_training_set(
                    X_train, y_train, X_test,
                    task_type='regression',
                    threshold=feature_threshold
                )
                print(f"  特征选择: {X_train.shape[1]} -> {len(selected_indices)} 特征")
            else:
                X_train_selected, X_test_selected = X_train, X_test
                selected_indices = list(range(X_train.shape[1]))

            # 3.3 Fold-wise标准化
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_selected)
            X_test_scaled = scaler.transform(X_test_selected)
            print(f"  标准化完成")

            # 3.4 模型训练
            model = SRMethodAdapter(
                method='pysr',
                seed=random_state + fold_id,
                epochs=niterations
            )

            # SRMethodAdapter需要 (features x samples) 格式
            X_train_transposed = X_train_scaled.T

            print(f"  开始训练PySR模型...")
            expression = model.fit(
                X_train_transposed, y_train,
                X_names=[f'x{i}' for i in range(X_train_transposed.shape[0])],
                y_name="y"
            )

            best_expr = model.get_expression()
            print(f"  学到的表达式: {best_expr}")

            # 3.5 预测
            # PySR的predict需要 (samples x features) 格式
            y_train_pred = model.model.predict(X_train_scaled)
            y_test_pred = model.model.predict(X_test_scaled)

            # 处理NaN/Inf
            y_train_pred = np.nan_to_num(y_train_pred, nan=0.0, posinf=1e6, neginf=-1e6)
            y_test_pred = np.nan_to_num(y_test_pred, nan=0.0, posinf=1e6, neginf=-1e6)

            # 3.6 评估
            test_metrics = get_regression_metrics(y_test, y_test_pred)
            train_metrics = get_regression_metrics(y_train, y_train_pred)

            print(f"  测试集 R2: {test_metrics['R-squared']:.4f}")
            print(f"  测试集 RMSE: {test_metrics['RMSE']:.2f}")

            # 保存结果
            fold_result = {
                'fold_id': fold_id,
                'status': 'success',
                'train_indices': train_idx.tolist(),
                'test_indices': test_idx.tolist(),
                'n_train_samples': len(y_train),
                'n_test_samples': len(y_test),
                'selected_features': selected_indices,
                'n_selected_features': len(selected_indices),
                'expression': str(best_expr),
                'train_metrics': train_metrics,
                'test_metrics': test_metrics
            }

            fold_results.append(fold_result)

        except Exception as e:
            print(f"  [WARNING] Fold {fold_id} 失败: {e}")
            import traceback
            traceback.print_exc()

            # 记录失败的fold
            fold_results.append({
                'fold_id': fold_id,
                'status': 'failed',
                'error': str(e)
            })

    # 4. 汇总结果
    print(f"\n{'='*70}")
    print("交叉验证结果汇总")
    print(f"{'='*70}")

    successful_folds = [f for f in fold_results if f['status'] == 'success']
    failed_folds = [f for f in fold_results if f['status'] == 'failed']

    print(f"总Fold数: {len(fold_results)}")
    print(f"成功Fold数: {len(successful_folds)}")
    print(f"失败Fold数: {len(failed_folds)}")
    print(f"成功率: {len(successful_folds)/len(fold_results):.2%}")

    if len(successful_folds) == 0:
        print("\n[ERROR] 所有Fold都失败了，无法计算汇总统计")
        return {
            'cv_method': cv_method,
            'fold_results': fold_results,
            'summary': {'error': 'All folds failed'}
        }

    # 计算汇总统计
    summary = aggregate_regression_results(successful_folds)

    # 打印汇总统计
    print(f"\n测试集性能 (Mean +/- Std):")
    print(f"  R2: {summary['test_r2']['mean']:.4f} +/- {summary['test_r2']['std']:.4f}")
    print(f"  RMSE: {summary['test_rmse']['mean']:.2f} +/- {summary['test_rmse']['std']:.2f}")
    print(f"  MAE: {summary['test_mae']['mean']:.2f} +/- {summary['test_mae']['std']:.2f}")

    # 打印表达式分布
    expressions = []
    for f in successful_folds:
        expr_str = str(f.get('expression', 'N/A'))
        # 如果是复杂对象，尝试提取sympy格式
        if 'sympy' in expr_str.lower() or 'complexity' in expr_str or len(expr_str) > 200:
            # 可能是完整的表达式对象，尝试提取clean表达式
            if 'equation' in str(f.get('expression', {})):
                expr_dict = f.get('expression', {})
                if isinstance(expr_dict, dict):
                    expr_str = expr_dict.get('equation', str(expr_dict))
                else:
                    expr_str = str(f.get('expression', 'N/A'))
            else:
                # 如果是字符串，截取前100个字符
                expr_str = expr_str[:100] + '...' if len(expr_str) > 100 else expr_str
        expressions.append(expr_str)

    unique_expressions = list(set(expressions))
    print(f"\n表达式分布:")
    for expr in unique_expressions:
        count = expressions.count(expr)
        print(f"  {expr}: {count} folds ({count/len(expressions):.1%})")

    print(f"{'='*70}\n")

    # 5. 保存结果
    cv_results = {
        'cv_method': cv_method,
        'random_state': random_state,
        'niterations': niterations,
        'do_feature_selection': do_feature_selection,
        'feature_threshold': feature_threshold,
        'augmentation': augmentation,
        'dataset_name': dataset_name,
        'target_column': target_column,
        'n_samples': len(X),
        'n_features': X.shape[1],
        'timestamp': datetime.now().isoformat(),
        'fold_results': fold_results,
        'summary': summary
    }

    save_regression_cv_results(cv_results, cv_method)

    return cv_results


def aggregate_regression_results(fold_results):
    """
    汇总回归交叉验证结果

    Args:
        fold_results: 成功fold的结果列表

    Returns:
        summary: 汇总统计字典
    """
    summary = {}

    # 测试集指标
    test_metrics = ['R-squared', 'RMSE', 'MAE']
    for metric in test_metrics:
        values = [f['test_metrics'][metric] for f in fold_results]
        # 统一键名格式：R-squared -> r2, RMSE -> rmse, MAE -> mae
        key = metric.lower().replace("-", "").replace("²", "2").replace("squared", "2")
        summary[f'test_{key}'] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'median': float(np.median(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'values': [float(v) for v in values]
        }

    # 训练集指标
    train_metrics = ['R-squared', 'RMSE', 'MAE']
    for metric in train_metrics:
        values = [f['train_metrics'][metric] for f in fold_results]
        # 统一键名格式：R-squared -> r2, RMSE -> rmse, MAE -> mae
        key = metric.lower().replace("-", "").replace("²", "2").replace("squared", "2")
        summary[f'train_{key}'] = {
            'mean': float(np.mean(values)),
            'std': float(np.std(values)),
            'median': float(np.median(values)),
            'min': float(np.min(values)),
            'max': float(np.max(values)),
            'values': [float(v) for v in values]
        }

    # 其他统计
    summary['n_successful_folds'] = len(fold_results)
    summary['success_rate'] = 1.0  # 只统计成功的fold

    # 特征数量统计
    n_features_list = [f['n_selected_features'] for f in fold_results]
    summary['n_selected_features'] = {
        'mean': float(np.mean(n_features_list)),
        'std': float(np.std(n_features_list)),
        'min': int(np.min(n_features_list)),
        'max': int(np.max(n_features_list))
    }

    return summary


def save_regression_cv_results(cv_results, cv_method):
    """
    保存回归CV结果

    Args:
        cv_results: CV结果字典
        cv_method: CV方法名称
    """
    # 创建输出目录
    output_dir = os.path.join(PROJECT_ROOT, 'results', 'investment_decision', 'regression_cv')
    os.makedirs(output_dir, exist_ok=True)

    # 生成文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f'regression_cv_results_{cv_method}_{timestamp}.json'
    output_path = os.path.join(output_dir, filename)

    # 保存结果
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(cv_results, f, ensure_ascii=False, indent=2)

    print(f"[E4_CV] 结果已保存: {output_path}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(
        description='E4: 回归任务交叉验证实验',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 10-fold交叉验证
  python E4_regression_cv.py --cv_method 10fold

  # LOOCV
  python E4_regression_cv.py --cv_method loocv

  # 使用数据增强
  python E4_regression_cv.py --cv_method 10fold --augmentation

  # 自定义参数
  python E4_regression_cv.py --cv_method 10fold --seed 123 --iterations 150

  # 生成对比报告和图表（需要先运行多个实验）
  python E4_regression_cv.py --generate_report
        """
    )

    parser.add_argument('--cv_method', type=str, default='10fold',
                       choices=['10fold', 'loocv'],
                       help='交叉验证方法 (默认: 10fold)')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子 (默认: 42)')
    parser.add_argument('--iterations', type=int, default=100,
                       help='PySR迭代次数 (默认: 100)')
    parser.add_argument('--no_feature_selection', action='store_true',
                       help='禁用特征选择')
    parser.add_argument('--feature_threshold', type=float, default=0.1,
                       help='特征选择相关性阈值 (默认: 0.1)')
    parser.add_argument('--augmentation', action='store_true',
                       help='启用数据增强')
    parser.add_argument('--generate_report', action='store_true',
                       help='生成对比报告和图表（基于已有结果）')

    args = parser.parse_args()

    # 如果只是生成报告
    if args.generate_report:
        results_dir = os.path.join(PROJECT_ROOT, 'results', 'investment_decision', 'regression_cv')
        print(f"\n[E4_CV] 生成对比报告...")
        generate_comparison_report(results_dir)
        plot_cv_comparison(results_dir)
        print("\n[E4_CV] 对比报告和图表生成完成！")
        return

    # 运行实验
    results = run_regression_cv_experiment(
        cv_method=args.cv_method,
        random_state=args.seed,
        niterations=args.iterations,
        do_feature_selection=not args.no_feature_selection,
        feature_threshold=args.feature_threshold,
        augmentation=args.augmentation
    )

    print("\n[E4_CV] 回归交叉验证实验完成！")
    print(f"[提示] 运行多个实验后，使用 --generate_report 生成对比报告和图表")


def generate_comparison_report(results_dir, output_filename='regression_cv_comparison_report.md'):
    """
    生成回归CV方法对比报告

    Args:
        results_dir: 结果目录路径
        output_filename: 输出文件名
    """
    results_path = Path(results_dir)
    output_path = results_path / output_filename

    # 查找所有回归CV结果文件
    json_files = list(results_path.glob('regression_cv_results_*.json'))

    if not json_files:
        print(f"[WARNING] 未找到回归CV结果文件")
        return

    # 读取所有结果
    results_data = {}
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                cv_method = data.get('cv_method', 'unknown')
                augmentation_status = 'with_augmentation' if data.get('augmentation') else 'without_augmentation'
                key = f"{cv_method}_{augmentation_status}"
                results_data[key] = data
        except Exception as e:
            print(f"[WARNING] 读取文件 {json_file} 失败: {e}")

    if not results_data:
        print(f"[WARNING] 没有有效的结果数据")
        return

    # 生成Markdown报告
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("# 回归交叉验证方法对比报告\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        # 汇总表格
        f.write("## 汇总对比\n\n")
        f.write("| CV方法 | 数据增强 | R² (mean±std) | RMSE (mean±std) | MAE (mean±std) | 成功Fold数 |\n")
        f.write("|--------|----------|---------------|-----------------|----------------|------------|\n")

        for key, data in results_data.items():
            cv_method = data.get('cv_method', 'unknown')
            augmentation = '是' if data.get('augmentation') else '否'
            summary = data.get('summary', {})

            r2_mean = summary.get('test_r2', {}).get('mean', 0)
            r2_std = summary.get('test_r2', {}).get('std', 0)
            rmse_mean = summary.get('test_rmse', {}).get('mean', 0)
            rmse_std = summary.get('test_rmse', {}).get('std', 0)
            mae_mean = summary.get('test_mae', {}).get('mean', 0)
            mae_std = summary.get('test_mae', {}).get('std', 0)
            n_folds = summary.get('n_successful_folds', 0)

            f.write(f"| {cv_method.upper()} | {augmentation} | "
                   f"{r2_mean:.4f}±{r2_std:.4f} | "
                   f"{rmse_mean:.2f}±{rmse_std:.2f} | "
                   f"{mae_mean:.2f}±{mae_std:.2f} | "
                   f"{n_folds} |\n")

        # 详细分析
        f.write("\n## 详细分析\n\n")

        for key, data in results_data.items():
            cv_method = data.get('cv_method', 'unknown')
            augmentation = '是' if data.get('augmentation') else '否'

            f.write(f"### {cv_method.upper()} (数据增强: {augmentation})\n\n")

            summary = data.get('summary', {})

            # 测试集指标
            f.write("#### 测试集性能\n\n")
            f.write("| 指标 | Mean | Std | Median | Min | Max |\n")
            f.write("|------|------|-----|--------|-----|-----|\n")

            for metric_name in ['test_r2', 'test_rmse', 'test_mae']:
                metric_data = summary.get(metric_name, {})
                f.write(f"| {metric_name.replace('test_', '').upper()} | "
                       f"{metric_data.get('mean', 0):.4f} | "
                       f"{metric_data.get('std', 0):.4f} | "
                       f"{metric_data.get('median', 0):.4f} | "
                       f"{metric_data.get('min', 0):.4f} | "
                       f"{metric_data.get('max', 0):.4f} |\n")

            # 训练集指标
            f.write("\n#### 训练集性能\n\n")
            f.write("| 指标 | Mean | Std | Median | Min | Max |\n")
            f.write("|------|------|-----|--------|-----|-----|\n")

            for metric_name in ['train_r2', 'train_rmse', 'train_mae']:
                metric_data = summary.get(metric_name, {})
                f.write(f"| {metric_name.replace('train_', '').upper()} | "
                       f"{metric_data.get('mean', 0):.4f} | "
                       f"{metric_data.get('std', 0):.4f} | "
                       f"{metric_data.get('median', 0):.4f} | "
                       f"{metric_data.get('min', 0):.4f} | "
                       f"{metric_data.get('max', 0):.4f} |\n")

            # 表达式分布
            f.write("\n#### 表达式分布\n\n")
            successful_folds = [f for f in data.get('fold_results', []) if f.get('status') == 'success']
            expressions = [f.get('expression', 'N/A') for f in successful_folds]
            unique_expressions = list(set(expressions))

            for expr in unique_expressions[:5]:  # 只显示前5个
                count = expressions.count(expr)
                f.write(f"- **{expr}**: {count} folds ({count/len(expressions):.1%})\n")

            if len(unique_expressions) > 5:
                f.write(f"- ... (共{len(unique_expressions)}个不同的表达式)\n")

            f.write("\n")

        # 结论和建议
        f.write("## 结论和建议\n\n")

        # 找出最佳方法
        best_r2_method = max(results_data.items(),
                            key=lambda x: x[1].get('summary', {}).get('test_r2', {}).get('mean', 0))
        best_r2_value = best_r2_method[1].get('summary', {}).get('test_r2', {}).get('mean', 0)

        f.write(f"### 最佳R²性能\n")
        f.write(f"- **方法**: {best_r2_method[0].replace('_', ' ').upper()}\n")
        f.write(f"- **R²**: {best_r2_value:.4f}\n\n")

        f.write(f"### 稳定性分析\n")
        for key, data in results_data.items():
            cv_method = data.get('cv_method', 'unknown')
            r2_std = data.get('summary', {}).get('test_r2', {}).get('std', 0)
            success_rate = data.get('summary', {}).get('success_rate', 0)
            f.write(f"- **{cv_method.upper()}**: R²标准差={r2_std:.4f}, 成功率={success_rate:.1%}\n")

        f.write("\n---\n")
        f.write("*此报告由E4_regression_cv.py自动生成*\n")

    print(f"[对比报告] 已生成: {output_path}")


def plot_cv_comparison(results_dir, output_filename='regression_cv_comparison.png'):
    """
    绘制回归CV方法对比图

    Args:
        results_dir: 结果目录路径
        output_filename: 输出文件名
    """
    results_path = Path(results_dir)
    output_path = results_path / output_filename

    # 查找所有回归CV结果文件
    json_files = list(results_path.glob('regression_cv_results_*.json'))

    if not json_files:
        print(f"[WARNING] 未找到回归CV结果文件")
        return

    # 读取所有结果
    plot_data = []
    for json_file in json_files:
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                cv_method = data.get('cv_method', 'unknown')
                augmentation = 'With Augmentation' if data.get('augmentation') else 'Without Augmentation'
                summary = data.get('summary', {})

                plot_data.append({
                    'CV Method': f"{cv_method.upper()}",
                    'Augmentation': augmentation,
                    'R2 Mean': summary.get('test_r2', {}).get('mean', 0),
                    'R2 Std': summary.get('test_r2', {}).get('std', 0),
                    'RMSE Mean': summary.get('test_rmse', {}).get('mean', 0),
                    'RMSE Std': summary.get('test_rmse', {}).get('std', 0),
                    'MAE Mean': summary.get('test_mae', {}).get('mean', 0),
                    'MAE Std': summary.get('test_mae', {}).get('std', 0),
                })
        except Exception as e:
            print(f"[WARNING] 读取文件 {json_file} 失败: {e}")

    if not plot_data:
        print(f"[WARNING] 没有有效的绘图数据")
        return

    df = pd.DataFrame(plot_data)

    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 创建对比图
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('回归交叉验证方法对比', fontsize=16, fontweight='bold')

    # R²对比（带误差条）
    ax = axes[0, 0]
    x_pos = np.arange(len(df))
    ax.bar(x_pos, df['R2 Mean'], yerr=df['R2 Std'],
           capsize=5, error_kw={'linewidth': 1}, alpha=0.7, color='skyblue')
    ax.set_xlabel('CV Method')
    ax.set_ylabel('R² Score')
    ax.set_title('R² 对比 (±标准差)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df['CV Method'], rotation=15, ha='right')
    ax.grid(True, alpha=0.3)
    for i, v in enumerate(df['R2 Mean']):
        ax.text(i, v + df['R2 Std'].iloc[i] + 0.02, f'{v:.3f}',
                ha='center', va='bottom', fontsize=9)

    # RMSE对比（带误差条）
    ax = axes[0, 1]
    ax.bar(x_pos, df['RMSE Mean'], yerr=df['RMSE Std'],
           capsize=5, error_kw={'linewidth': 1}, alpha=0.7, color='lightcoral')
    ax.set_xlabel('CV Method')
    ax.set_ylabel('RMSE')
    ax.set_title('RMSE 对比 (±标准差)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df['CV Method'], rotation=15, ha='right')
    ax.grid(True, alpha=0.3)
    for i, v in enumerate(df['RMSE Mean']):
        ax.text(i, v + df['RMSE Std'].iloc[i] + 1, f'{v:.1f}',
                ha='center', va='bottom', fontsize=9)

    # MAE对比（带误差条）
    ax = axes[1, 0]
    ax.bar(x_pos, df['MAE Mean'], yerr=df['MAE Std'],
           capsize=5, error_kw={'linewidth': 1}, alpha=0.7, color='lightgreen')
    ax.set_xlabel('CV Method')
    ax.set_ylabel('MAE')
    ax.set_title('MAE 对比 (±标准差)')
    ax.set_xticks(x_pos)
    ax.set_xticklabels(df['CV Method'], rotation=15, ha='right')
    ax.grid(True, alpha=0.3)
    for i, v in enumerate(df['MAE Mean']):
        ax.text(i, v + df['MAE Std'].iloc[i] + 1, f'{v:.1f}',
                ha='center', va='bottom', fontsize=9)

    # 综合雷达图
    ax = axes[1, 1]
    ax = plt.subplot(2, 2, 4, projection='polar')
    metrics = ['R2 Mean', 'RMSE Mean', 'MAE Mean']
    # 标准化（越高越好，RMSE和MAE需要反转）
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]

    for _, row in df.iterrows():
        values = [
            row['R2 Mean'],
            -row['RMSE Mean'],  # 负号使误差越小越好
            -row['MAE Mean']
        ]
        # 归一化到0-1
        max_val = max(abs(v) for v in values)
        if max_val > 0:
            values = [v / max_val for v in values]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=row['CV Method'])
        ax.fill(angles, values, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(['R²', '-RMSE', '-MAE'])
    ax.set_ylim(0, 1)
    ax.set_title('综合性能雷达图 (归一化)')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.grid(True)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[对比图表] 已生成: {output_path}")


if __name__ == "__main__":
    main()
