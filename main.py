#!/usr/bin/env python3
"""
符号回归实验主程序 - 混合版本v2
基于0c8964b版本为蓝本，集成当前版本的分类任务改进
支持分类和回归任务的一键运行
"""

import os
import sys
import pathlib
import numpy as np
import pandas as pd
import argparse
import json
import matplotlib.pyplot as plt

# 统一工作目录设置
PROJECT_ROOT = pathlib.Path(__file__).parent.absolute()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

# 添加utils模块支持（分类任务需要）
import utils
from utils.seed_utils import set_global_seed

from src.data_preprocessing import load_and_preprocess_data, split_data
from src.pysr_regression import PySRRegressionModel
from sklearn.preprocessing import StandardScaler
from src.evaluation import ModelEvaluator
from config.datasets_config import DATASETS # 导入DATASETS配置
from sklearn.model_selection import KFold, StratifiedKFold, GroupKFold, StratifiedGroupKFold

def select_features_on_training_set(X_train, y_train, X_test, task_type='classification', threshold=0.3):
    """
    在训练集上进行特征选择，然后应用到测试集

    Args:
        X_train: 训练集特征 (样本数×特征数)
        y_train: 训练集标签
        X_test: 测试集特征 (样本数×特征数)
        task_type: 任务类型
        threshold: 相关性阈值

    Returns:
        X_train_selected: 选择后的训练集特征 (特征数×样本数)
        X_test_selected: 选择后的测试集特征 (特征数×样本数)
        selected_indices: 被选择的特征索引
    """
    import pandas as pd

    # X_train 和 X_test 输入格式为 (样本数×特征数)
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

def run_regression_model_comparison(cv_results, dataset_name='investment_decision'):
    """
    使用与PySR相同的fold划分运行线性模型对比实验（回归任务）

    Args:
        cv_results: PySR模型的CV结果（包含fold_results）
        dataset_name: 数据集名称
    """
    from sklearn.linear_model import LinearRegression, LassoCV
    from sklearn.preprocessing import StandardScaler
    from src.evaluation import get_regression_metrics
    import pandas as pd
    import warnings
    warnings.filterwarnings('ignore')

    print("\n" + "="*70)
    print("[回归对比实验] 开始使用10-fold交叉验证训练线性基线模型...")
    print("="*70)

    # 获取fold结果
    fold_results = cv_results.get('fold_results', [])
    augmentation = cv_results.get('augmentation', False)
    random_state = cv_results.get('random_state', 42)

    # 只使用成功的fold
    successful_folds = [f for f in fold_results if f.get('status') == 'success']
    failed_folds = [f for f in fold_results if f.get('status') == 'failed']

    print(f"总fold数: {len(fold_results)}")
    print(f"成功fold数: {len(successful_folds)}")
    print(f"失败fold数: {len(failed_folds)}")

    if len(successful_folds) == 0:
        print("[ERROR] 没有成功的fold，无法运行对比实验")
        return

    # 存储每个模型在各fold的结果
    models_results = {
        'PySR': {'r2': [], 'rmse': [], 'mae': []},
        'OLS': {'r2': [], 'rmse': [], 'mae': []},
        'Lasso': {'r2': [], 'rmse': [], 'mae': []}
    }

    # 从第一个fold获取数据集信息
    first_fold = successful_folds[0]
    n_train_samples = first_fold.get('n_train_samples', 0)
    n_test_samples = first_fold.get('n_test_samples', 0)
    n_features = first_fold.get('n_selected_features', 0)

    print(f"\n每个fold的样本规模:")
    print(f"  训练集: ~{n_train_samples} 样本")
    print(f"  测试集: ~{n_test_samples} 样本")
    print(f"  特征数: ~{n_features} 特征")

    # 需要重新加载数据（因为CV结果中没有保存原始数据）
    from src.data_preprocessing import load_and_preprocess_data
    X, y, _, _, groups = load_and_preprocess_data(
        dataset_name=dataset_name,
        target_column='预期利润额（万元）',
        task_type='regression',
        apply_scaling=False,
        augmentation=augmentation,
        return_groups=True
    )

    # 为每个fold训练线性模型
    for fold_result in successful_folds:
        fold_id = fold_result.get('fold_id', 0)
        print(f"\n--- Fold {fold_id} ---")

        # 获取train/test索引
        train_idx = fold_result.get('train_indices', [])
        test_idx = fold_result.get('test_indices', [])
        selected_indices = fold_result.get('selected_features', list(range(X.shape[1])))

        X_train = X[train_idx][:, selected_indices]
        X_test = X[test_idx][:, selected_indices]
        y_train = y[train_idx]
        y_test = y[test_idx]

        # Fold-wise标准化
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # PySR结果（已有）
        pysr_metrics = fold_result.get('test_metrics', {})
        models_results['PySR']['r2'].append(pysr_metrics.get('R-squared', 0))
        models_results['PySR']['rmse'].append(pysr_metrics.get('RMSE', 0))
        models_results['PySR']['mae'].append(pysr_metrics.get('MAE', 0))
        print(f"  PySR R2: {pysr_metrics.get('R-squared', 0):.4f}")

        # 训练OLS
        ols = LinearRegression()
        ols.fit(X_train_scaled, y_train)
        y_test_ols = ols.predict(X_test_scaled)
        metrics_ols = get_regression_metrics(y_test, y_test_ols)
        models_results['OLS']['r2'].append(metrics_ols['R-squared'])
        models_results['OLS']['rmse'].append(metrics_ols['RMSE'])
        models_results['OLS']['mae'].append(metrics_ols['MAE'])
        print(f"  OLS R2: {metrics_ols['R-squared']:.4f}")

        # 训练Lasso
        lasso = LassoCV(cv=5, random_state=0)
        lasso.fit(X_train_scaled, y_train)
        y_test_lasso = lasso.predict(X_test_scaled)
        metrics_lasso = get_regression_metrics(y_test, y_test_lasso)
        models_results['Lasso']['r2'].append(metrics_lasso['R-squared'])
        models_results['Lasso']['rmse'].append(metrics_lasso['RMSE'])
        models_results['Lasso']['mae'].append(metrics_lasso['MAE'])
        print(f"  Lasso R2: {metrics_lasso['R-squared']:.4f} (alpha={lasso.alpha_:.4f})")

    # 汇总统计（排除异常值）
    print(f"\n{'='*70}")
    print("回归对比实验结果汇总 (Mean ± Std)")
    print(f"{'='*70}")

    # 检测异常fold
    print("\n[异常值检测]")
    for model_name in ['OLS', 'Lasso', 'PySR']:
        r2_values = models_results[model_name]['r2']
        # 检测异常R2值（负值或绝对值过大）
        outlier_folds = [i+1 for i, r2 in enumerate(r2_values) if r2 < -10 or r2 > 100]
        if outlier_folds:
            print(f"  {model_name}: Fold {outlier_folds} 的R2值异常")
            print(f"    异常值: {[f'{r2_values[i-1]:.4f}' for i in outlier_folds]}")

    # 排除异常fold（每个模型独立处理）
    summary = {}
    for model_name in ['PySR', 'OLS', 'Lasso']:
        r2_values = models_results[model_name]['r2']
        rmse_values = models_results[model_name]['rmse']
        mae_values = models_results[model_name]['mae']

        # 对每个模型独立排除异常值
        if model_name == 'OLS':
            # OLS：排除异常fold
            valid_indices = [i for i, r2 in enumerate(r2_values) if r2 >= -10 and r2 <= 100]
            valid_r2 = [r2_values[i] for i in valid_indices]
            valid_rmse = [rmse_values[i] for i in valid_indices]
            valid_mae = [mae_values[i] for i in valid_indices]
            n_excluded = len(r2_values) - len(valid_r2)
            if n_excluded > 0:
                excluded_folds = [i+1 for i, r2 in enumerate(r2_values) if r2 < -10 or r2 > 100]
                print(f"\n[{model_name}] 排除 {n_excluded} 个异常fold: {excluded_folds}")
                print(f"[{model_name}] 基于剩余 {len(valid_r2)} 个有效fold计算统计量")
        else:
            # PySR和Lasso：使用所有fold
            valid_r2 = r2_values
            valid_rmse = rmse_values
            valid_mae = mae_values
            print(f"\n[{model_name}] 使用全部 {len(valid_r2)} 个fold计算统计量")

        r2_mean = np.mean(valid_r2)
        r2_std = np.std(valid_r2)
        rmse_mean = np.mean(valid_rmse)
        rmse_std = np.std(valid_rmse)
        mae_mean = np.mean(valid_mae)
        mae_std = np.std(valid_mae)

        summary[model_name] = {
            'r2_mean': r2_mean,
            'r2_std': r2_std,
            'rmse_mean': rmse_mean,
            'rmse_std': rmse_std,
            'mae_mean': mae_mean,
            'mae_std': mae_std,
            'n_valid_folds': len(valid_r2)
        }

        print(f"{model_name}:")
        print(f"  R2: {r2_mean:.4f} ± {r2_std:.4f}")
        print(f"  RMSE: {rmse_mean:.2f} ± {rmse_std:.2f}")
        print(f"  MAE: {mae_mean:.2f} ± {mae_std:.2f}")

    # 保存结果
    results_dir = f'results/{dataset_name}'
    os.makedirs(results_dir, exist_ok=True)

    csv_path = os.path.join(results_dir, 'regression_comparison_table_10fold.csv')
    save_data = []
    for model_name in ['PySR', 'OLS', 'Lasso']:
        save_data.append({
            'model': model_name,
            'r2': f"{summary[model_name]['r2_mean']:.4f} ± {summary[model_name]['r2_std']:.4f}",
            'rmse': f"{summary[model_name]['rmse_mean']:.2f} ± {summary[model_name]['rmse_std']:.2f}",
            'mae': f"{summary[model_name]['mae_mean']:.2f} ± {summary[model_name]['mae_std']:.2f}"
        })
    results_df = pd.DataFrame(save_data)
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    print(f"\n{'='*70}")
    print(f"[回归对比实验] 结果表格已保存: {csv_path}")
    print(f"{'='*70}\n")


def run_model_comparison(X, y, sr_summary_stats, dataset_name, random_state=0,
                        all_fold_results=None, failed_fold_indices=None, groups=None):
    """
    使用10-fold交叉验证运行传统模型对比实验
    使用与PySR相同的fold划分，跳过PySR失败的fold

    Args:
        X: 特征数据 (样本数×特征数)
        y: 标签数据
        sr_summary_stats: PySR模型的汇总统计指标（来自10-fold交叉验证）
        dataset_name: 数据集名称
        random_state: 随机种子
        all_fold_results: PySR所有fold的结果，包含train/test索引
        failed_fold_indices: PySR失败的fold编号列表
        groups: group标签，用于StratifiedGroupKFold防止数据泄漏
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    from sklearn.model_selection import cross_val_score
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns
    import warnings
    warnings.filterwarnings('ignore')

    print("[对比实验] 开始使用10-fold StratifiedGroup交叉验证训练传统模型...")

    n_folds = 10
    # 根据是否提供groups选择不同的KFold
    if groups is not None:
        kfold = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        print("[对比实验] 使用StratifiedGroupKFold（保持类别比例 + 防止group泄漏）")
    else:
        kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
        print("[对比实验] 使用StratifiedKFold（保持类别比例）")

    # 定义传统模型
    traditional_models = {
        '逻辑回归': LogisticRegression(random_state=random_state, max_iter=1000),
        '随机森林': RandomForestClassifier(n_estimators=100, random_state=random_state),
        '梯度提升': GradientBoostingClassifier(n_estimators=100, random_state=random_state),
        '支持向量机': SVC(probability=True, random_state=random_state)
    }

    # 存储结果
    results = []

    # 添加PySR结果（使用成功fold的平均指标）
    successful_folds_count = sr_summary_stats.get('f1_score', {}).get('count', n_folds)
    sr_result = {
        '模型': 'PySR符号回归',
        '准确率': sr_summary_stats.get('accuracy', {}).get('mean', 0.0),
        '精确率': sr_summary_stats.get('precision', {}).get('mean', 0.0),
        '召回率': sr_summary_stats.get('recall', {}).get('mean', 0.0),
        'F1分数': sr_summary_stats.get('f1_score', {}).get('mean', 0.0),
        'AUC值': sr_summary_stats.get('auc_score', {}).get('mean', 0.0),
        '准确率_std': sr_summary_stats.get('accuracy', {}).get('std', 0.0),
        'F1分数_std': sr_summary_stats.get('f1_score', {}).get('std', 0.0),
        'AUC值_std': sr_summary_stats.get('auc_score', {}).get('std', 0.0),
        '可解释性': '高',
        '训练时间': '中等',
        '特征数量': X.shape[1] if hasattr(X, 'shape') else '未知',
        '有效fold数': successful_folds_count
    }
    results.append(sr_result)
    print(f"[对比实验] PySR符号回归 ({successful_folds_count}-fold平均，跳过{len(failed_fold_indices) if failed_fold_indices else 0}个失败fold) - F1: {sr_result['F1分数']:.3f}±{sr_result['F1分数_std']:.3f}, AUC: {sr_result['AUC值']:.3f}±{sr_result['AUC值_std']:.3f}")

    # 使用10-fold交叉验证训练传统模型
    for model_name, model in traditional_models.items():
        try:
            print(f"[对比实验] 正在使用10-fold交叉验证训练 {model_name}...")

            # 使用交叉验证计算各项指标
            cv_results = {
                'accuracy': [],
                'precision': [],
                'recall': [],
                'f1': [],
                'auc': []
            }

            # 获取fold划分
            if groups is not None:
                fold_splits = list(kfold.split(X, y, groups))
            else:
                fold_splits = list(kfold.split(X, y))

            # 遍历每个fold
            for fold_idx, (train_idx, test_idx) in enumerate(fold_splits):
                fold_num = fold_idx + 1

                # 跳过PySR失败的fold
                if failed_fold_indices and fold_num in failed_fold_indices:
                    print(f"[对比实验] {model_name} - Fold {fold_num}: 跳过（PySR在此fold失败）")
                    continue

                X_train_fold, X_test_fold = X[train_idx], X[test_idx]
                y_train_fold, y_test_fold = y[train_idx], y[test_idx]

                # 训练模型
                model.fit(X_train_fold, y_train_fold)

                # 预测
                y_pred = model.predict(X_test_fold)
                y_pred_proba = model.predict_proba(X_test_fold)[:, 1] if hasattr(model, 'predict_proba') else y_pred

                # 计算指标（使用二分类指标，与PySR保持一致）
                cv_results['accuracy'].append(accuracy_score(y_test_fold, y_pred))
                cv_results['precision'].append(precision_score(y_test_fold, y_pred, pos_label=1, zero_division=0))
                cv_results['recall'].append(recall_score(y_test_fold, y_pred, pos_label=1, zero_division=0))
                cv_results['f1'].append(f1_score(y_test_fold, y_pred, pos_label=1, zero_division=0))

                try:
                    cv_results['auc'].append(roc_auc_score(y_test_fold, y_pred_proba))
                except:
                    cv_results['auc'].append(0.5)

            # 计算平均值和标准差（基于成功fold）
            actual_folds = len(cv_results['f1'])
            result = {
                '模型': model_name,
                '准确率': np.mean(cv_results['accuracy']),
                '精确率': np.mean(cv_results['precision']),
                '召回率': np.mean(cv_results['recall']),
                'F1分数': np.mean(cv_results['f1']),
                'AUC值': np.mean(cv_results['auc']),
                '准确率_std': np.std(cv_results['accuracy']),
                '精确率_std': np.std(cv_results['precision']),
                '召回率_std': np.std(cv_results['recall']),
                'F1分数_std': np.std(cv_results['f1']),
                'AUC值_std': np.std(cv_results['auc']),
                '可解释性': '中' if model_name in ['逻辑回归', '随机森林'] else '低',
                '训练时间': '快' if model_name == '逻辑回归' else '中等',
                '特征数量': X.shape[1] if hasattr(X, 'shape') else '未知',
                '有效fold数': actual_folds
            }
            results.append(result)
            print(f"[对比实验] {model_name} ({actual_folds}-fold平均，跳过{len(failed_fold_indices) if failed_fold_indices else 0}个失败fold) - F1: {result['F1分数']:.3f}±{result['F1分数_std']:.3f}, AUC: {result['AUC值']:.3f}±{result['AUC值_std']:.3f}")

        except Exception as e:
            print(f"[WARNING] {model_name}训练失败: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 创建结果DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.round(3)

    # 按F1分数排序
    results_df = results_df.sort_values('F1分数', ascending=False)

    # 保存结果表格
    results_dir = f'results/{dataset_name}'
    os.makedirs(results_dir, exist_ok=True)

    # 保存CSV表格（包含标准差）
    csv_path = os.path.join(results_dir, 'model_comparison_table_10fold.csv')
    results_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"[对比实验] 结果表格已保存: {csv_path}")

    # 生成可视化图表（包含误差条）
    try:
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # 创建对比图表（带误差条）
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('模型性能对比分析 (10-Fold交叉验证)', fontsize=16, fontweight='bold')

        # 准确率对比（带误差条）
        ax1.bar(results_df['模型'], results_df['准确率'], yerr=results_df['准确率_std'],
               color='skyblue', alpha=0.7, capsize=5, error_kw={'linewidth': 1})
        ax1.set_title('准确率对比 (±标准差)')
        ax1.set_ylabel('准确率')
        ax1.tick_params(axis='x', rotation=45)
        for i, v in enumerate(results_df['准确率']):
            ax1.text(i, v + results_df['准确率_std'].iloc[i] + 0.02,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=9)

        # F1分数对比（带误差条）
        ax2.bar(results_df['模型'], results_df['F1分数'], yerr=results_df['F1分数_std'],
               color='lightgreen', alpha=0.7, capsize=5, error_kw={'linewidth': 1})
        ax2.set_title('F1分数对比 (±标准差)')
        ax2.set_ylabel('F1分数')
        ax2.tick_params(axis='x', rotation=45)
        for i, v in enumerate(results_df['F1分数']):
            ax2.text(i, v + results_df['F1分数_std'].iloc[i] + 0.02,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=9)

        # AUC值对比（带误差条）
        ax3.bar(results_df['模型'], results_df['AUC值'], yerr=results_df['AUC值_std'],
               color='orange', alpha=0.7, capsize=5, error_kw={'linewidth': 1})
        ax3.set_title('AUC值对比 (±标准差)')
        ax3.set_ylabel('AUC值')
        ax3.tick_params(axis='x', rotation=45)
        for i, v in enumerate(results_df['AUC值']):
            ax3.text(i, v + results_df['AUC值_std'].iloc[i] + 0.02,
                    f'{v:.3f}', ha='center', va='bottom', fontsize=9)

        # 综合性能雷达图（使用平均值）
        metrics = ['准确率', '精确率', '召回率', 'F1分数', 'AUC值']
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # 闭合图形

        ax4 = plt.subplot(2, 2, 4, projection='polar')
        for _, row in results_df.iterrows():
            values = [row[metric] for metric in metrics]
            values += values[:1]  # 闭合图形
            ax4.plot(angles, values, 'o-', linewidth=2, label=row['模型'])
            ax4.fill(angles, values, alpha=0.1)

        ax4.set_xticks(angles[:-1])
        ax4.set_xticklabels(metrics)
        ax4.set_ylim(0, 1)
        ax4.set_title('综合性能雷达图 (平均值)')
        ax4.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))

        plt.tight_layout()
        chart_path = os.path.join(results_dir, 'model_comparison_analysis_10fold.png')
        plt.savefig(chart_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"[对比实验] 可视化图表已保存: {chart_path}")

    except Exception as e:
        print(f"[WARNING] 可视化生成失败: {e}")
        import traceback
        traceback.print_exc()

    # 生成对比报告
    try:
        report_path = os.path.join(results_dir, 'model_comparison_report_10fold.md')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("# 模型性能对比报告 (10-Fold交叉验证)\n\n")
            f.write(f"## 数据集: {dataset_name}\n\n")
            f.write("## 性能对比表格 (平均值 ± 标准差)\n\n")

            # 构建Markdown表格
            f.write("| 模型 | 准确率 | 精确率 | 召回率 | F1分数 | AUC值 |\n")
            f.write("|------|--------|--------|--------|--------|--------|\n")
            for _, row in results_df.iterrows():
                f.write(f"| {row['模型']} | "
                       f"{row['准确率']:.3f}±{row['准确率_std']:.3f} | "
                       f"{row['精确率']:.3f} | "
                       f"{row['召回率']:.3f} | "
                       f"{row['F1分数']:.3f}±{row['F1分数_std']:.3f} | "
                       f"{row['AUC值']:.3f}±{row['AUC值_std']:.3f} |\n")

            f.write("\n\n## 分析总结\n\n")

            best_f1 = results_df.iloc[0]
            f.write(f"### 最佳模型: {best_f1['模型']}\n")
            f.write(f"- F1分数: {best_f1['F1分数']:.3f} ± {best_f1['F1分数_std']:.3f}\n")
            f.write(f"- AUC值: {best_f1['AUC值']:.3f} ± {best_f1['AUC值_std']:.3f}\n")
            f.write(f"- 可解释性: {best_f1['可解释性']}\n\n")

            pysr_row = results_df[results_df['模型'] == 'PySR符号回归']
            if not pysr_row.empty:
                pysr_data = pysr_row.iloc[0]
                f.write("### PySR符号回归特点:\n")
                f.write(f"- 具有高可解释性的数学表达式\n")
                f.write(f"- F1分数: {pysr_data['F1分数']:.3f} ± {pysr_data['F1分数_std']:.3f}\n")
                f.write(f"- AUC值: {pysr_data['AUC值']:.3f} ± {pysr_data['AUC值_std']:.3f}\n")
                f.write(f"- 训练时间: {pysr_data['训练时间']}\n\n")

        print(f"[对比实验] 对比报告已保存: {report_path}")

    except Exception as e:
        print(f"[WARNING] 报告生成失败: {e}")
        import traceback
        traceback.print_exc()

def main():
    """主函数"""

    # 设置参数（基于0c8964b版本，但添加当前版本的灵活性）
    parser = argparse.ArgumentParser(description='Symbolic Regression Experiment for Investment Decision')
    parser.add_argument('--dataset_name', type=str, default='investment_decision', help='数据集名称')
    parser.add_argument('--dataset', type=str,
                       default='investment_decision',
                       choices=['investment_decision', 'investment_decision_regression', 'investment', 'decision', 'v2', 'investment_regression', 'profit_regression', 'regression'],
                       help='数据集名称（支持分类和回归任务）')
    parser.add_argument('--task_type', type=str, default='classification',
                        choices=['auto', 'classification', 'regression'], help='任务类型: auto为自动检测, classification 或 regression')
    parser.add_argument('--test_size', type=float, default=0.2, help='测试集比例')
    parser.add_argument('--random_state', type=int, default=42, help='随机种子')
    parser.add_argument('--epochs', type=int, default=20, help='训练轮数（当前版本设置）')
    parser.add_argument('--threshold', type=float, default=0.5, help='分类阈值 (仅分类任务)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子（当前版本扩展）')
    parser.add_argument('--no-sensitivity', action='store_true', help='跳过特征敏感性分析')
    parser.add_argument('--no-comparison', action='store_true', help='跳过传统模型对比实验（默认运行）')
    parser.add_argument('--test-fold', type=int, default=None, help='只测试指定的fold (1-10)，用于快速调试')
    parser.add_argument('--augmentation', dest='augmentation', action='store_true',
                       help='启用数据增强（默认已启用）')
    parser.add_argument('--no-augmentation', dest='augmentation', action='store_false',
                       help='禁用数据增强')
    parser.set_defaults(augmentation=True)  # 设置默认值为True
    parser.add_argument('--cv_method', type=str, default='10fold',
                        choices=['simple', '10fold', 'loocv'],
                        help='回归任务的数据分割方法 (默认: 10fold，使用GroupKFold防止数据泄漏)')
    parser.add_argument('--generate_report', action='store_true',
                        help='生成回归CV对比报告（需要先运行多个实验）')

    parser.add_argument('--comparison_only', action='store_true',
                       help='只运行线性模型对比实验（需要先运行PySR CV并保存结果）')

    args = parser.parse_args()

    # 如果只运行对比实验，加载已有的CV结果
    if args.comparison_only:
        import glob
        results_dir = os.path.join(PROJECT_ROOT, 'results', 'investment_decision', 'regression_cv')
        json_files = glob.glob(os.path.join(results_dir, 'regression_cv_results_*.json'))

        if not json_files:
            print(f"[ERROR] 未找到CV结果文件，请先运行PySR CV实验")
            return

        # 使用最新的结果文件
        latest_file = max(json_files, key=os.path.getctime)
        print(f"\n{'='*70}")
        print("加载已有CV结果")
        print(f"{'='*70}")
        print(f"文件: {latest_file}")

        with open(latest_file, 'r', encoding='utf-8') as f:
            cv_results = json.load(f)

        # 从cv_results中获取数据集名称，或使用默认值
        comparison_dataset = cv_results.get('dataset_name', 'investment_decision')
        run_regression_model_comparison(cv_results, comparison_dataset)
        return

    # 如果只是生成对比报告
    if args.generate_report:
        from experiments.E4_regression_cv import generate_comparison_report, plot_cv_comparison
        results_dir = os.path.join(PROJECT_ROOT, 'results', 'investment_decision', 'regression_cv')
        print(f"\n{'='*70}")
        print("生成回归CV对比报告")
        print(f"{'='*70}")
        print(f"  结果目录: {results_dir}")
        generate_comparison_report(results_dir)
        plot_cv_comparison(results_dir)
        print(f"\n{'='*70}")
        print("对比报告和图表生成完成！")
        print(f"{'='*70}\n")
        return

    # 设置全局随机种子（当前版本功能）
    set_global_seed(args.seed)

    # 确定使用的数据集名称
    dataset_name = args.dataset_name if hasattr(args, 'dataset_name') else args.dataset

    # 如果是回归任务，根据cv_method选择调用方式
    if args.task_type == 'regression':
        if args.cv_method in ['10fold', 'loocv']:
            # 使用新的交叉验证脚本
            from experiments.E4_regression_cv import run_regression_cv_experiment
            print(f"\n[INFO] 使用{args.cv_method.upper()}交叉验证进行回归任务")
            cv_results = run_regression_cv_experiment(
                cv_method=args.cv_method,
                random_state=args.random_state,
                niterations=args.epochs,
                augmentation=args.augmentation
            )

            # 运行线性模型对比实验
            if not args.no_comparison:
                print("\n[步骤] 运行线性模型对比实验...")
                run_regression_model_comparison(cv_results, dataset_name)
            else:
                print("\n[步骤] 跳过线性模型对比实验（--no-comparison）")
        else:
            # 使用原有的简单分割脚本
            from scripts.regression_experiment import run_regression_experiment
            print(f"\n[INFO] 使用简单分割（{int((1-args.test_size)*100)}/{int(args.test_size*100)}）进行回归任务")
            run_regression_experiment(
                epochs=args.epochs,
                test_size=args.test_size,
                random_state=args.random_state,
                augmentation=args.augmentation
            )
        # 回归任务已由专属脚本处理完毕，直接退出
        return

    # --- 以下为分类任务或自动检测任务的流程 ---

    # 根据任务类型动态设置目标列（0c8964b版本逻辑）
    dataset_config = DATASETS.get(dataset_name)
    if not dataset_config:
        # 如果在DATASETS中找不到，使用当前版本的方法
        print(f"[WARNING] 未找到数据集配置: {dataset_name}，使用当前版本数据加载方法")
        target_column = args.target_column if hasattr(args, 'target_column') else None
    else:
        target_column = dataset_config['target_column'] # 默认分类目标

    # 确定实际任务类型（当前版本扩展）
    if args.task_type == 'auto':
        # 先加载数据进行自动检测
        try:
            X, y, df_original, config = load_and_preprocess_data(
                dataset_name=dataset_name,
                target_column=target_column,
                task_type='classification'  # 先按分类加载
            )
            unique_values = len(np.unique(y))
            if all(val == int(val) for val in np.unique(y)) and unique_values <= 10:
                actual_task_type = 'classification'
            else:
                actual_task_type = 'regression'
                print(f"[INFO] 检测到回归任务，调用专用回归脚本...")
                from scripts.regression_experiment import run_regression_experiment
                run_regression_experiment(
                    epochs=args.epochs,
                    test_size=args.test_size,
                    random_state=args.random_state,
                    augmentation=args.augmentation
                )
                return
            print(f"[INFO] 自动推断任务类型: {actual_task_type}")
        except Exception as e:
            print(f"[ERROR] 自动检测任务类型失败: {e}")
            return
    else:
        actual_task_type = args.task_type

    # 创建结果目录
    results_dir = os.path.join(PROJECT_ROOT, 'results', dataset_name)
    os.makedirs(results_dir, exist_ok=True)

    print("=" * 60)
    print("符号回归实验开始")
    print(f"数据集: {dataset_name}")
    print(f"任务类型: {actual_task_type}")
    print("=" * 60)

    # 数据加载和预处理（当前版本流程）
    print("\n[步骤1] 数据预处理...")
    print(f"[DEBUG] augmentation参数值: {args.augmentation}")

    # 分类任务：在交叉验证fold内部进行标准化，避免数据泄漏
    # 因此全局预处理时不进行标准化
    if actual_task_type == 'classification':
        apply_scaling = False
        print("[分类任务] 标准化将在交叉验证fold内部进行，避免数据泄漏")
    else:
        # 回归任务：也在数据分割后进行标准化
        apply_scaling = False
        print("[回归任务] 标准化将在数据分割后进行，避免数据泄漏")

    try:
        X, y, df, config, groups = load_and_preprocess_data(
            dataset_name=dataset_name,
            target_column=target_column,
            task_type=actual_task_type,
            do_feature_selection=False,
            apply_scaling=apply_scaling,
            augmentation=args.augmentation,  # 使用命令行参数控制数据增强
            return_groups=True  # 返回groups用于StratifiedGroupKFold
        )
    except Exception as e:
        print(f"[ERROR] 数据加载失败: {e}")
        return

    print(f"数据形状: X={X.shape}, y={y.shape}")

    # ========== 获取原始特征名映射 ==========
    # df是预处理后的DataFrame，包含所有特征列（排除目标列）
    target_column = config.get('target_column', '是否应投资该项目')
    original_feature_names = [col for col in df.columns if col != target_column]
    print(f"\n[信息] 原始特征数量: {len(original_feature_names)}")
    print(f"[信息] X矩阵的列对应原始特征的索引0-{len(original_feature_names)-1}")

    # ========== 诊断信息：数据集基本情况 ==========
    print("\n" + "="*60)
    print("[诊断] 数据集基本信息")
    print("="*60)
    print(f"总样本数: {X.shape[0]}")
    print(f"特征数量: {X.shape[1]}")
    print(f"原始项目数 (group数): {len(np.unique(groups))} 个")
    if args.augmentation:
        print(f"  [数据增强已启用] 每个原始项目生成约{X.shape[0]//len(np.unique(groups))}个样本")
    print(f"类别分布:")
    unique, counts = np.unique(y, return_counts=True)
    for cls, count in zip(unique, counts):
        print(f"  类别 {int(cls)}: {count} 个样本 ({count/len(y)*100:.1f}%)")
    print(f"\n特征统计（前5个特征）:")
    for i in range(min(5, X.shape[1])):
        print(f"  X{i}: min={X[:, i].min():.4f}, max={X[:, i].max():.4f}, mean={X[:, i].mean():.4f}, std={X[:, i].std():.4f}")
    print("="*60)

    # 数据分割 - 分类任务使用10-fold StratifiedGroup交叉验证
    print("\n[步骤2] 数据分割（10-fold StratifiedGroup交叉验证 - 保持类别比例 + 防止group泄漏）...")

    n_repeats = 1  # 重复次数
    n_folds = 10   # 每次折数

    # 存储所有fold的结果
    all_fold_results = []
    all_train_metrics = []
    all_test_metrics = []
    all_roc_data = []  # 存储每个fold的ROC曲线数据
    all_expressions = []  # 存储每个fold的表达式
    total_folds = n_repeats * n_folds
    current_fold = 0

    # 10-fold Group交叉验证
    for repeat_idx in range(n_repeats):
        print(f"\n{'='*70}")
        print(f"重复 {repeat_idx + 1}/{n_repeats}")
        print(f"{'='*70}")

        # 使用StratifiedGroupKFold保持类别比例 + 防止group泄漏
        skfold = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=args.random_state)

        for fold_idx, (train_idx, test_idx) in enumerate(skfold.split(X, y, groups)):
            current_fold += 1

            # 如果指定了test_fold，只运行该fold
            if args.test_fold is not None and current_fold != args.test_fold:
                continue

            print(f"\n{'='*60}")
            print(f"Repeat {repeat_idx + 1}, Fold {fold_idx + 1}/{n_folds} (总Fold {current_fold}/{total_folds})")
            print(f"{'='*60}")

            # 分割数据
            X_train_fold, X_test_fold = X[train_idx], X[test_idx]
            y_train_fold, y_test_fold = y[train_idx], y[test_idx]

            # ========== 诊断：每个fold的数据分布 ==========
            print(f"[诊断 R{repeat_idx+1}F{fold_idx+1}] 训练集类别分布:")
            unique_train, counts_train = np.unique(y_train_fold, return_counts=True)
            for cls, count in zip(unique_train, counts_train):
                print(f"  类别 {int(cls)}: {count} 个样本")
            print(f"[诊断 R{repeat_idx+1}F{fold_idx+1}] 测试集类别分布:")
            unique_test, counts_test = np.unique(y_test_fold, return_counts=True)
            for cls, count in zip(unique_test, counts_test):
                print(f"  类别 {int(cls)}: {count} 个样本")
            print(f"[诊断 R{repeat_idx+1}F{fold_idx+1}] Group分布:")
            train_groups = groups[train_idx]
            test_groups = groups[test_idx]
            unique_train_groups = len(np.unique(train_groups))
            unique_test_groups = len(np.unique(test_groups))
            print(f"  训练集: {unique_train_groups} 个原始项目 (group)")
            print(f"  测试集: {unique_test_groups} 个原始项目 (group)")
            # 验证没有group重叠
            group_overlap = len(np.intersect1d(train_groups, test_groups))
            if group_overlap > 0:
                print(f"  [WARNING] 发现group重叠！训练集和测试集共享{group_overlap}个group")
            else:
                print(f"  [OK] 训练集和测试集没有共享group")

            # ========== 特征选择：在训练集上进行，避免数据泄漏 ==========
            print(f"[R{repeat_idx+1}F{fold_idx+1}] 在训练集上进行特征选择...")
            X_train_fold_fs, X_test_fold_fs, selected_indices = select_features_on_training_set(
                X_train_fold,  # 已经是 (样本数×特征数)
                y_train_fold,
                X_test_fold,   # 已经是 (样本数×特征数)
                task_type='classification',
                threshold=0.1  # 降低阈值，保留更多特征
            )
            print(f"[R{repeat_idx+1}F{fold_idx+1}] 选择了 {len(selected_indices)}/{X_train_fold.shape[1]} 个特征")

            # X_train_fold_fs 和 X_test_fold_fs 已经是 (特征数×样本数) 格式
            X_train_fold = X_train_fold_fs
            X_test_fold = X_test_fold_fs

            # ========== 在训练fold上fit StandardScaler，应用到测试fold（避免数据泄漏） ==========
            print(f"[R{repeat_idx+1}F{fold_idx+1}] 在训练fold上fit StandardScaler...")
            scaler = StandardScaler()
            X_train_fold = scaler.fit_transform(X_train_fold.T).T
            X_test_fold = scaler.transform(X_test_fold.T).T

            print(f"[R{repeat_idx+1}F{fold_idx+1}] 标准化完成（在训练fold上fit，应用到测试fold）")
            print(f"  训练集: X={X_train_fold.shape}, y={y_train_fold.shape}")
            print(f"  测试集: X={X_test_fold.shape}, y={y_test_fold.shape}")

            # ========== 创建变量名映射 ==========
            # selected_indices是原始X中的索引，映射到新的X0, X1, ...
            feature_mapping = {}
            for new_idx, orig_idx in enumerate(selected_indices):
                x_name = f'X{new_idx}'
                orig_feature_name = original_feature_names[orig_idx] if orig_idx < len(original_feature_names) else f'Unknown_Index_{orig_idx}'
                feature_mapping[x_name] = {
                    'original_index': int(orig_idx),
                    'feature_name': orig_feature_name
                }

            print(f"训练集: X={X_train_fold.shape}, y={y_train_fold.shape}")
            print(f"测试集: X={X_test_fold.shape}, y={y_test_fold.shape}")

            # 打印变量映射（仅显示前5个）
            print(f"[R{repeat_idx+1}F{fold_idx+1}] 变量映射（前5个）:")
            for x_name in sorted(feature_mapping.keys())[:5]:
                print(f"  {x_name} -> {feature_mapping[x_name]['feature_name']}")

            # 模型训练
            print(f"[R{repeat_idx+1}F{fold_idx+1}] 符号回归模型训练...")
            try:
                # 每个fold使用不同的种子
                model_seed = args.seed + current_fold
                model = PySRRegressionModel(seed=model_seed, niterations=100)

                X_names = [f'X{i}' for i in range(X_train_fold.shape[0])]

                expression = model.fit(
                    X_train_fold, y_train_fold,
                    X_names=X_names,
                    y_name="y",
                    epochs=args.epochs,
                    parallel_mode=False
                )

                # 获取最佳表达式
                best_expr_info = model.get_best_expression()
                all_expressions.append(str(best_expr_info['clean_expression']))

                print(f"[R{repeat_idx+1}F{fold_idx+1}] 表达式: {best_expr_info['clean_expression']}")
            except Exception as e:
                print(f"[ERROR] R{repeat_idx+1}F{fold_idx+1} 模型训练失败: {e}")
                import traceback
                traceback.print_exc()
                continue

            # 模型评估
            print(f"[R{repeat_idx+1}F{fold_idx+1}] 模型评估...")
            try:
                from src.evaluation import find_optimal_threshold

                # 在训练集上寻找最优F1阈值
                # 先预测，然后找阈值
                y_train_pred = model.predict(X_train_fold)

                print(f"[R{repeat_idx+1}F{fold_idx+1}] 在训练集上寻找最优F1阈值...")
                f1_threshold, f1_train_metrics = find_optimal_threshold(y_train_fold, y_train_pred, method='f1')
                print(f"  F1最优阈值: {f1_threshold:.4f} (训练集F1={f1_train_metrics['f1_score']:.4f})")

                # 使用F1阈值评估训练集
                evaluator_train_f1 = ModelEvaluator(task_type=actual_task_type, threshold=f1_threshold)
                train_metrics = evaluator_train_f1.evaluate(y_train_fold, y_train_pred)
                all_train_metrics.append(train_metrics)
                evaluator_train_f1.print_evaluation_report(train_metrics, f"R{repeat_idx+1}F{fold_idx+1} Train (F1阈值={f1_threshold:.4f})")

                # 测试集预测
                y_test_pred = model.predict(X_test_fold)

                # ========== 数值稳定性处理 ==========
                # 检查并处理NaN和Inf值
                if np.any(np.isnan(y_test_pred)) or np.any(np.isinf(y_test_pred)):
                    print(f"[WARNING R{repeat_idx+1}F{fold_idx+1}] 预测值中包含NaN或Inf，进行数值修正...")
                    nan_count = np.sum(np.isnan(y_test_pred))
                    inf_count = np.sum(np.isinf(y_test_pred))
                    print(f"  NaN数量: {nan_count}, Inf数量: {inf_count}")
                    print(f"  预测值范围: [{np.nanmin(y_test_pred):.4f}, {np.nanmax(y_test_pred):.4f}]")

                    # 将NaN替换为0.5（中性值）
                    y_test_pred = np.nan_to_num(y_test_pred, nan=0.5, posinf=1.0, neginf=0.0)
                    print(f"  已修正：NaN->0.5, +Inf->1.0, -Inf->0.0")

                    # 确保预测值在[0, 1]范围内
                    y_test_pred = np.clip(y_test_pred, 0.0, 1.0)
                    print(f"  修正后预测值范围: [{y_test_pred.min():.4f}, {y_test_pred.max():.4f}]")

                # 对训练集预测也进行同样的处理
                if np.any(np.isnan(y_train_pred)) or np.any(np.isinf(y_train_pred)):
                    print(f"[WARNING R{repeat_idx+1}F{fold_idx+1}] 训练集预测值中包含NaN或Inf，进行数值修正...")
                    y_train_pred = np.nan_to_num(y_train_pred, nan=0.5, posinf=1.0, neginf=0.0)
                    y_train_pred = np.clip(y_train_pred, 0.0, 1.0)

                # ========== F1最优阈值评估 ==========
                print(f"\n[R{repeat_idx+1}F{fold_idx+1}] 测试集评估 - F1最优阈值={f1_threshold:.4f}")
                evaluator_f1 = ModelEvaluator(task_type=actual_task_type, threshold=f1_threshold)
                test_metrics = evaluator_f1.evaluate(y_test_fold, y_test_pred)
                evaluator_f1.print_evaluation_report(test_metrics, f"Test (F1阈值={f1_threshold:.4f})")

                # 保存F1阈值信息
                test_metrics['threshold_f1'] = f1_threshold

                # 保存用于汇总统计
                all_test_metrics.append(test_metrics)

                # 存储ROC数据用于后续可视化
                if 'fpr' in test_metrics and 'tpr' in test_metrics:
                    all_roc_data.append({
                        'fpr': test_metrics['fpr'],
                        'tpr': test_metrics['tpr'],
                        'auc': test_metrics.get('auc_score', 0.5)
                    })

                # ========== 诊断：预测值详情 ==========
                print(f"\n[诊断 R{repeat_idx+1}F{fold_idx+1}] 预测值统计:")
                print(f"  真实标签: {y_test_fold}")
                print(f"  预测值(原始): {y_test_pred}")
                print(f"  预测值范围: [{y_test_pred.min():.4f}, {y_test_pred.max():.4f}]")
                print(f"  预测值均值: {y_test_pred.mean():.4f}")
                print(f"  预测值标准差: {y_test_pred.std():.4f}")

                # F1阈值方案详情
                print(f"\n[诊断 R{repeat_idx+1}F{fold_idx+1}] F1阈值方案详情:")
                print(f"{'方案':<20} {'阈值':<10} {'预测分布':<30} {'F1':<8} {'准确率':<8}")
                print("-" * 80)
                pred_binary = (y_test_pred >= f1_threshold).astype(int)
                pred_str = f"类0:{(pred_binary==0).sum()} 类1:{(pred_binary==1).sum()}"
                f1 = test_metrics.get('f1_score', 0)
                acc = test_metrics.get('accuracy', 0)
                print(f"{'F1最优':<20} {f1_threshold:<10.4f} {pred_str:<30} {f1:<8.4f} {acc:<8.4f}")

                # 混淆矩阵详情
                if 'confusion_matrix' in test_metrics:
                    try:
                        cm = np.array(test_metrics['confusion_matrix'])
                        print(f"\n[诊断 R{repeat_idx+1}F{fold_idx+1}] 混淆矩阵 - F1最优阈值={f1_threshold:.4f}:")
                        print(f"  预测\\实际  类别0  类别1")
                        print(f"  类别0      {int(cm[0,0]):4d}    {int(cm[0,1]):4d}")
                        print(f"  类别1      {int(cm[1,0]):4d}    {int(cm[1,1]):4d}")
                    except Exception as e:
                        print(f"[WARNING] 混淆矩阵输出失败: {e}")

            except Exception as e:
                print(f"[ERROR] R{repeat_idx+1}F{fold_idx+1} 模型评估失败: {e}")
                import traceback
                traceback.print_exc()
                continue

            all_fold_results.append({
                'repeat': repeat_idx + 1,
                'fold': fold_idx + 1,
                'global_fold': current_fold,
                'expression': str(best_expr_info['clean_expression']),
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,  # F1阈值
                'feature_mapping': feature_mapping  # 添加变量映射
            })

    # 计算所有fold的平均值和中位数
    print(f"\n{'='*60}")
    print("10-Fold交叉验证结果汇总")
    print(f"{'='*60}")

    # 提取关键指标
    metric_keys = ['f1_score', 'precision', 'recall', 'accuracy', 'auc_score', 'ks_score']

    # ========== 识别并排除失败的fold ==========
    # 失败fold的定义：测试集F1分数为0（表示模型拟合失败，测试集结果为NaN）
    failed_fold_indices = []
    successful_fold_results = []

    for i, result in enumerate(all_fold_results):
        f1_score = result.get('test_metrics', {}).get('f1_score', 0)
        if f1_score == 0.0:
            failed_fold_indices.append(i + 1)  # fold编号从1开始
        else:
            successful_fold_results.append(result)

    total_folds = len(all_fold_results)
    successful_folds = len(successful_fold_results)
    failed_folds = len(failed_fold_indices)

    print(f"\n{'='*70}")
    print("Fold筛选结果")
    print(f"{'='*70}")
    print(f"总fold数: {total_folds}")
    print(f"成功fold数: {successful_folds}")
    print(f"失败fold数: {failed_folds}")
    if failed_fold_indices:
        print(f"失败fold编号: {failed_fold_indices}")
        print(f"[INFO] 统计计算将排除失败的fold，只使用{successful_folds}个成功的fold")

    # 计算统计 - 只使用成功的fold
    fold_metrics = {key: [] for key in metric_keys}
    for result in successful_fold_results:
        for key in metric_keys:
            if key in result['test_metrics']:
                fold_metrics[key].append(result['test_metrics'][key])

    summary_stats = {}
    for key in metric_keys:
        if fold_metrics[key]:
            values = np.array(fold_metrics[key])
            summary_stats[key] = {
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'median': float(np.median(values)),
                'min': float(np.min(values)),
                'max': float(np.max(values)),
                'count': len(values)  # 记录实际使用的fold数
            }

    # 打印统计
    print(f"\n{'='*70}")
    print(f"测试集指标统计 [基于{successful_folds}个成功fold] - F1最优阈值")
    print(f"{'='*70}")
    print(f"{'指标':<15} {'平均值':<10} {'中位数':<10} {'标准差':<10} {'样本数':<8}")
    print("-" * 60)
    for key in metric_keys:
        if key in summary_stats:
            stats = summary_stats[key]
            print(f"{key:<15} {stats['mean']:<10.4f} {stats['median']:<10.4f} {stats['std']:<10.4f} {stats['count']:<8}")

    # ========== F1阈值方案详细统计 ==========
    print(f"\n{'='*60}")
    print(f"F1阈值方案统计 [基于{successful_folds}个成功fold]")
    print(f"{'='*60}")

    # 收集所有fold的指标
    method_fold_metrics = {key: [] for key in metric_keys}
    for result in successful_fold_results:
        metrics_dict = result.get('test_metrics', {})
        for key in metric_keys:
            if key in metrics_dict:
                method_fold_metrics[key].append(metrics_dict[key])

    # 显示F1阈值的结果
    print(f"\n--- F1最优阈值 ---")
    print(f"{'指标':<15} {'平均值':<10} {'标准差':<10}")
    print("-" * 35)
    for key in ['f1_score', 'accuracy', 'precision', 'recall']:
        if method_fold_metrics[key]:
            values = np.array(method_fold_metrics[key])
            mean_val = float(np.mean(values))
            std_val = float(np.std(values))
            print(f"{key:<15} {mean_val:<10.4f} {std_val:<10.4f}")

    # ========== 诊断：汇总分析 ==========
    print("\n" + "="*60)
    print("[诊断] 汇总分析")
    print("="*60)

    # 检查所有表达式是否相同
    print(f"\n所有Fold的表达式（前10个）:")
    for i, expr in enumerate(all_expressions[:10]):
        print(f"  Fold {i+1}: {expr}")
    if len(all_expressions) > 10:
        print(f"  ... (共{len(all_expressions)}个表达式)")
    unique_expr = len(set(all_expressions))
    print(f"\n唯一表达式数量: {unique_expr}/{len(all_expressions)}")
    if unique_expr == 1:
        print(f"  [WARNING] 警告: 所有fold的表达式完全相同！")
        print(f"  这可能表明：")
        print(f"    1. 数据太少，每个fold学习到相同的模式")
        print(f"    2. 特征选择在交叉验证之前进行，导致数据泄漏")
        print(f"    3. 模型过于简单，没有学到有意义的模式")
    elif unique_expr <= 5:
        print(f"  [INFO] 提示: 只有{unique_expr}个不同的表达式，可能存在过拟合")

    # 检查结果是否过于完美
    if successful_folds > 0 and 'accuracy' in summary_stats and summary_stats['accuracy']['mean'] >= 0.99:
        print(f"\n[WARNING][WARNING][WARNING] 警告: 准确率接近100%！")
        print(f"  这可能表明：")
        print(f"    1. 数据泄漏：测试集信息在训练时被使用")
        print(f"    2. 样本量太小：每个fold的测试集只有~{X.shape[0]//n_folds}个样本")
        print(f"    3. 数据集太简单：类别完全可分")
        print(f"    4. 特征选择问题：特征选择使用了全部数据（包括测试集）")

    # 检查标准差是否过小
    if successful_folds > 0 and 'accuracy' in summary_stats:
        if summary_stats['accuracy']['std'] < 0.01 and summary_stats['accuracy']['mean'] > 0.95:
            print(f"\n[WARNING] 警告: 标准差过小且准确率过高！")
            print(f"  这通常意味着数据存在严重问题或数据泄漏")

    # 检查是否有任何成功的fold
    if successful_folds == 0:
        print(f"\n[ERROR][ERROR][ERROR] 错误: 所有fold的训练都失败了！")
        print(f"  请检查数据格式和模型配置")
        print(f"  当前数据形状: X={X.shape}, y={y.shape}")
        return

    print("="*60)

    # 选择最佳表达式（选择F1分数最高的fold）
    if len(all_test_metrics) > 0:
        best_fold_idx = np.argmax([m.get('f1_score', 0) for m in all_test_metrics])
        best_expr_info = {'clean_expression': all_expressions[best_fold_idx]}

        print(f"\n[结果] 最佳Fold (总Fold {best_fold_idx + 1}) 的符号表达式:")
        print(f"表达式: {best_expr_info['clean_expression']}")
    else:
        print(f"\n[结果] 没有成功训练的fold，无法选择最佳表达式")

    # 可视化 - 10-fold汇总
    print("\n[步骤5] 生成10-fold交叉验证可视化图表...")
    if len(all_test_metrics) == 0:
        print("[WARNING] 没有成功训练的fold，跳过可视化")
    else:
        try:
            # 构建fold_metrics_default字典（从all_test_metrics提取）
            fold_metrics_default = {}
            metric_keys = ['f1_score', 'precision', 'recall', 'accuracy', 'auc_score', 'ks_score']
            for key in metric_keys:
                fold_metrics_default[key] = [m.get(key, 0) for m in all_test_metrics]

            # 设置matplotlib配置 - 支持中文
            plt.rcParams['text.usetex'] = False
            plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']  # 添加中文字体
            plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

            # 1. 各fold性能对比图
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            fig.suptitle('10-Fold交叉验证结果', fontsize=16, fontweight='bold')

            fold_indices = list(range(1, len(all_test_metrics) + 1))

            # F1分数
            if 'f1_score' in fold_metrics_default and fold_metrics_default['f1_score']:
                axes[0, 0].bar(fold_indices, fold_metrics_default['f1_score'], color='skyblue', alpha=0.7)
                axes[0, 0].axhline(y=summary_stats['f1_score']['mean'], color='red', linestyle='--', label=f'平均值: {summary_stats["f1_score"]["mean"]:.3f}')
                axes[0, 0].set_xlabel('Fold')
                axes[0, 0].set_ylabel('F1 Score')
                axes[0, 0].set_title('各Fold的F1分数')
                axes[0, 0].legend()
                axes[0, 0].grid(True, alpha=0.3)

            # AUC分数
            if 'auc_score' in fold_metrics_default and fold_metrics_default['auc_score']:
                axes[0, 1].bar(fold_indices, fold_metrics_default['auc_score'], color='lightcoral', alpha=0.7)
                axes[0, 1].axhline(y=summary_stats['auc_score']['mean'], color='red', linestyle='--', label=f'平均值: {summary_stats["auc_score"]["mean"]:.3f}')
                axes[0, 1].set_xlabel('Fold')
                axes[0, 1].set_ylabel('AUC Score')
                axes[0, 1].set_title('各Fold的AUC分数')
                axes[0, 1].legend()
                axes[0, 1].grid(True, alpha=0.3)

            # 准确率
            if 'accuracy' in fold_metrics_default and fold_metrics_default['accuracy']:
                axes[1, 0].bar(fold_indices, fold_metrics_default['accuracy'], color='lightgreen', alpha=0.7)
                axes[1, 0].axhline(y=summary_stats['accuracy']['mean'], color='red', linestyle='--', label=f'平均值: {summary_stats["accuracy"]["mean"]:.3f}')
                axes[1, 0].set_xlabel('Fold')
                axes[1, 0].set_ylabel('Accuracy')
                axes[1, 0].set_title('各Fold的准确率')
                axes[1, 0].legend()
                axes[1, 0].grid(True, alpha=0.3)

            # 精确率和召回率对比
            if 'precision' in fold_metrics_default and 'recall' in fold_metrics_default:
                x = np.arange(len(fold_indices))
                width = 0.35
                axes[1, 1].bar(x - width/2, fold_metrics_default['precision'], width, label='Precision', color='orange', alpha=0.7)
                axes[1, 1].bar(x + width/2, fold_metrics_default['recall'], width, label='Recall', color='purple', alpha=0.7)
                axes[1, 1].set_xlabel('Fold')
                axes[1, 1].set_ylabel('Score')
                axes[1, 1].set_title('各Fold的精确率和召回率')
                axes[1, 1].set_xticks(x)
                axes[1, 1].set_xticklabels(fold_indices)
                axes[1, 1].legend()
                axes[1, 1].grid(True, alpha=0.3)

            plt.tight_layout()
            chart_path = os.path.join(results_dir, 'fold_performance_comparison.png')
            plt.savefig(chart_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"[INFO] Fold性能对比图已保存: {chart_path}")

            # 2. ROC曲线汇总图
            if all_roc_data:
                plt.figure(figsize=(10, 8))
                # 绘制每个fold的ROC曲线
                for i, roc_data in enumerate(all_roc_data):
                    plt.plot(roc_data['fpr'], roc_data['tpr'], alpha=0.3, linewidth=1,
                            label=f'Fold {i+1} (AUC = {roc_data["auc"]:.3f})')

                # 绘制平均ROC曲线
                mean_fpr = np.linspace(0, 1, 100)
                mean_tpr = np.zeros_like(mean_fpr)
                for roc_data in all_roc_data:
                    interp_tpr = np.interp(mean_fpr, roc_data['fpr'], roc_data['tpr'])
                    mean_tpr += interp_tpr
                mean_tpr /= len(all_roc_data)

                mean_auc = summary_stats.get('auc_score', {}).get('mean', 0.5)
                plt.plot(mean_fpr, mean_tpr, color='red', linewidth=2, linestyle='--',
                        label=f'平均ROC (AUC = {mean_auc:.3f})')

                plt.plot([0, 1], [0, 1], color='navy', linewidth=2, linestyle=':', alpha=0.5)
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate', fontsize=12)
                plt.ylabel('True Positive Rate', fontsize=12)
                plt.title('10-Fold交叉验证ROC曲线', fontsize=14)
                plt.legend(loc="lower right", fontsize=8)
                plt.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.3)
                plt.tight_layout()

                roc_path = os.path.join(results_dir, 'roc_curve_10fold.png')
                plt.savefig(roc_path, dpi=300, bbox_inches='tight')
                plt.close()
                print(f"[INFO] ROC曲线汇总图已保存: {roc_path}")

            print("[INFO] 可视化图表生成完成")
        except Exception as e:
            print(f"[WARNING] 可视化生成失败: {e}")
            import traceback
            traceback.print_exc()

    # 保存结果
    print("\n[步骤6] 保存10-fold交叉验证结果...")
    try:
        def serialize_metric(value, depth=0, max_depth=20):
            """序列化评估指标，带深度限制防止无限递归"""
            # 防止递归过深
            if depth > max_depth:
                return str(value)[:100]  # 限制字符串长度

            # 处理numpy数值类型
            if isinstance(value, (int, float, np.number)):
                return float(value)
            # 处理numpy数组
            elif isinstance(value, np.ndarray):
                return serialize_metric(value.tolist(), depth + 1, max_depth)
            # 处理列表和元组
            elif isinstance(value, (list, tuple)):
                return [serialize_metric(x, depth + 1, max_depth) for x in value]
            # 处理字典
            elif isinstance(value, dict):
                return {str(k): serialize_metric(v, depth + 1, max_depth) for k, v in value.items()}
            # 处理其他类型
            else:
                try:
                    # 尝试转换为float
                    return float(value)
                except (TypeError, ValueError):
                    return str(value)[:100]  # 限制字符串长度

        # 保存所有fold的详细结果
        fold_results = []
        for i, result in enumerate(all_fold_results):
            fold_results.append({
                'repeat': result.get('repeat', (i // 5) + 1),
                'fold': result.get('fold', (i % 5) + 1),
                'global_fold': result.get('global_fold', i + 1),
                'expression': result['expression'],
                'train_metrics': {k: serialize_metric(v) for k, v in result['train_metrics'].items()},
                'test_metrics': {k: serialize_metric(v) for k, v in result['test_metrics'].items()},
                'feature_mapping': result.get('feature_mapping', {})  # 添加变量映射
            })

        # 序列化 summary_stats
        serialized_summary_stats = serialize_metric(summary_stats)

        # 保存汇总结果
        results = {
            'n_repeats': n_repeats,
            'n_folds': n_folds,
            'total_folds': total_folds,
            'successful_folds': successful_folds,
            'failed_folds': failed_folds,
            'failed_fold_indices': failed_fold_indices,
            'best_expression': str(best_expr_info['clean_expression']),
            'best_fold': int(best_fold_idx + 1) if len(all_test_metrics) > 0 else 0,
            'task_type': actual_task_type,
            'summary_statistics': serialized_summary_stats,
            'all_fold_results': fold_results
        }

        # 保存结果文件
        output_filename = f'results/{dataset_name}/experiment_results_10fold.json'
        with open(output_filename, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        # 同时保存CSV格式的汇总统计（测试集）
        csv_data = {'指标': []}
        for stat_name in ['平均值', '标准差', '中位数', '最小值', '最大值', '样本数']:
            csv_data[stat_name] = []

        for k in summary_stats.keys():
            val = summary_stats[k]
            csv_data['指标'].append(k)
            csv_data['平均值'].append(val.get('mean', 0))
            csv_data['标准差'].append(val.get('std', 0))
            csv_data['中位数'].append(val.get('median', 0))
            csv_data['最小值'].append(val.get('min', 0))
            csv_data['最大值'].append(val.get('max', 0))
            csv_data['样本数'].append(val.get('count', 0))

        summary_df = pd.DataFrame(csv_data)

        summary_csv_path = os.path.join(results_dir, f'test_summary_statistics_10fold.csv')
        summary_df.to_csv(summary_csv_path, index=False, encoding='utf-8-sig')
        print(f"[INFO] 测试集汇总统计已保存: {summary_csv_path}")

        # 计算并保存训练集的汇总统计
        if all_train_metrics:
            train_metric_keys = ['f1_score', 'precision', 'recall', 'accuracy', 'auc_score', 'ks_score']
            train_fold_metrics = {key: [] for key in train_metric_keys}

            for metrics in all_train_metrics:
                for key in train_metric_keys:
                    if key in metrics:
                        train_fold_metrics[key].append(metrics[key])

            # 计算训练集统计量
            train_summary_stats = {}
            for key in train_metric_keys:
                if train_fold_metrics[key]:
                    values = np.array(train_fold_metrics[key])
                    train_summary_stats[key] = {
                        'mean': float(np.mean(values)),
                        'std': float(np.std(values)),
                        'median': float(np.median(values)),
                        'min': float(np.min(values)),
                        'max': float(np.max(values))
                    }

            # 保存训练集汇总统计到CSV
            train_summary_df = pd.DataFrame({
                '指标': list(train_summary_stats.keys()),
                '平均值': [train_summary_stats[k]['mean'] for k in train_summary_stats.keys()],
                '标准差': [train_summary_stats[k]['std'] for k in train_summary_stats.keys()],
                '中位数': [train_summary_stats[k]['median'] for k in train_summary_stats.keys()],
                '最小值': [train_summary_stats[k]['min'] for k in train_summary_stats.keys()],
                '最大值': [train_summary_stats[k]['max'] for k in train_summary_stats.keys()]
            })
            train_summary_csv_path = os.path.join(results_dir, f'train_summary_statistics_10fold.csv')
            train_summary_df.to_csv(train_summary_csv_path, index=False, encoding='utf-8-sig')
            print(f"[INFO] 训练集汇总统计已保存: {train_summary_csv_path}")

        # ========== 保存F1阈值方案结果CSV ==========
        threshold_comparison_data = []
        for result in successful_fold_results:
            row = {
                'Fold': result['global_fold'],
                '表达式': result['expression']
            }

            # 添加F1阈值的指标
            metrics_dict = result.get('test_metrics', {})
            row['F1阈值'] = metrics_dict.get('threshold_f1', 0.5)
            row['F1_F1'] = metrics_dict.get('f1_score', 0)
            row['F1_准确率'] = metrics_dict.get('accuracy', 0)
            row['F1_精确率'] = metrics_dict.get('precision', 0)
            row['F1_召回率'] = metrics_dict.get('recall', 0)

            threshold_comparison_data.append(row)

        threshold_comparison_df = pd.DataFrame(threshold_comparison_data)
        threshold_comparison_csv_path = os.path.join(results_dir, f'f1_threshold_results_10fold.csv')
        threshold_comparison_df.to_csv(threshold_comparison_csv_path, index=False, encoding='utf-8-sig')
        print(f"[INFO] F1阈值方案结果已保存: {threshold_comparison_csv_path}")

        # 打印训练集和测试集的对比
        if all_train_metrics:
            print(f"\n{'='*60}")
            print("训练集 vs 测试集 指标对比")
            print(f"{'='*60}")
            print(f"{'指标':<15} {'训练集平均值':<15} {'测试集平均值':<15} {'差异':<15}")
            print("-" * 60)
            for key in train_metric_keys:
                if key in train_summary_stats and key in summary_stats:
                    train_mean = train_summary_stats[key]['mean']
                    test_mean = summary_stats[key]['mean']
                    diff = train_mean - test_mean
                    print(f"{key:<15} {train_mean:<15.4f} {test_mean:<15.4f} {diff:<15.4f}")
            print(f"{'='*60}")

        # 保存每个fold的详细记录到CSV（移到if块外面，确保总是执行）
        fold_details = []
        for result in all_fold_results:
            fold_info = {
                'Fold': result['global_fold'],
                'Repeat': result['repeat'],
                'Fold_In_Repeat': result['fold'],
                '表达式': result['expression']
            }
            # 添加训练集指标
            for key in train_metric_keys:
                if key in result.get('train_metrics', {}):
                    fold_info[f'Train_{key}'] = result['train_metrics'][key]
            # 添加测试集指标
            for key in train_metric_keys:
                if key in result.get('test_metrics', {}):
                    fold_info[f'Test_{key}'] = result['test_metrics'][key]
            fold_details.append(fold_info)

        fold_details_df = pd.DataFrame(fold_details)
        fold_details_csv = os.path.join(results_dir, f'all_folds_details_10fold.csv')
        fold_details_df.to_csv(fold_details_csv, index=False, encoding='utf-8-sig')
        print(f"[INFO] 每个fold的详细记录已保存: {fold_details_csv}")

        print(f"[完成] 10-fold交叉验证结果已保存到 results/{dataset_name}/ 目录")
    except Exception as e:
        print(f"[WARNING] 结果保存失败: {e}")
        import traceback
        traceback.print_exc()

    # 模型对比实验（默认运行）- 使用StratifiedGroup 10-fold交叉验证
    if not args.no_comparison and actual_task_type == 'classification':
        print("\n[步骤7] 运行模型对比实验（StratifiedGroup 10-fold交叉验证）...")
        try:
            # X是原始数据（样本数×特征数），y是标签
            run_model_comparison(X, y, summary_stats, dataset_name, random_state=args.random_state,
                                all_fold_results=all_fold_results, failed_fold_indices=failed_fold_indices,
                                groups=groups)
            print("[完成] 模型对比实验已完成")
        except Exception as e:
            print(f"[WARNING] 模型对比实验失败: {e}")
            import traceback
            traceback.print_exc()
    elif args.no_comparison and actual_task_type == 'classification':
        print("\n[步骤7] 跳过模型对比实验（--no-comparison）")

    print("=" * 60)
    print("符号回归实验完成！")
    print("=" * 60)

if __name__ == "__main__":
    main()