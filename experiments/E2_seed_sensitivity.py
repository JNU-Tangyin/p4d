"""
E2: Seed敏感性分析
评估PySR在不同随机种子下的性能稳定性
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

from utils.seed_utils import set_global_seed
from experiments.common import (
    load_dataset, load_cv_splits,
    process_fold, evaluate_classification, find_optimal_threshold_custom
)
from experiments.E1_sr_comparison import SRMethodAdapter


def run_seed_sensitivity_analysis(seeds=[0, 1, 42, 123, 999], n_folds=10,
                                    feature_threshold=0.1, niterations=100, augmentation=False):
    """
    运行Seed敏感性分析

    Args:
        seeds: 种子列表
        n_folds: 折数
        feature_threshold: 特征选择阈值
        niterations: PySR训练迭代次数
        augmentation: 是否启用数据增强（仅分类任务有效，默认False）

    Returns:
        results_df: 所有seed和fold的结果
    """
    print(f"\n{'='*70}")
    print("E2: Seed Sensitivity Analysis")
    print(f"{'='*70}")
    print(f"Seeds: {seeds}")
    print(f"Folds per seed: {n_folds}")
    print(f"{'='*70}\n")

    # 1. 加载数据
    X, y, config = load_dataset('investment_decision', task_type='classification', augmentation=augmentation)

    # 2. 加载固定CV划分（增广版本使用单独的CV划分）
    suffix = '_augmented' if augmentation else ''
    cv_path = f'outputs/cv_splits_seed42{suffix}.json'
    cv_splits = load_cv_splits(cv_path)
    print(f"[E2] 已加载固定CV划分: {cv_path}")

    # 3. 对每个seed运行10-fold CV
    all_results = []

    for seed in seeds:
        print(f"\n{'='*70}")
        print(f"Seed {seed} - 10-fold CV")
        print(f"{'='*70}")

        # 设置全局种子
        set_global_seed(seed)

        for fold_idx in range(n_folds):
            fold_name = f'fold_{fold_idx}'
            print(f"\n[Seed {seed}] Fold {fold_idx + 1}/{n_folds}")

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

            # 创建特征名称
            selected_indices = process_info['selected_indices']
            X_names = [f'X{i}' for i in range(len(selected_indices))]

            # 训练PySR模型
            try:
                model = SRMethodAdapter(method='pysr', seed=seed, epochs=niterations)
                expression = model.fit(X_train_processed, y_train_fold, X_names=X_names)
                clean_expr = model.get_expression()

                # 预测
                y_train_pred = model.predict_proba(X_train_processed)
                y_test_pred = model.predict_proba(X_test_processed)

                # 处理NaN/Inf
                y_test_pred = np.nan_to_num(y_test_pred, nan=0.5, posinf=1.0, neginf=0.0)
                y_test_pred = np.clip(y_test_pred, 0.0, 1.0)

                # F1阈值选择
                f1_threshold, _ = find_optimal_threshold_custom(
                    y_train_fold, y_train_pred, method='f1'
                )

                # 测试集评估
                test_metrics = evaluate_classification(y_test_fold, y_test_pred, threshold=f1_threshold)

                # 记录结果
                fold_result = {
                    'seed': seed,
                    'fold': fold_idx,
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
                all_results.append(fold_result)

                print(f"  测试集结果: F1={test_metrics['f1_score']:.4f}, AUC={test_metrics['auc_score']:.4f}")

            except Exception as e:
                print(f"  [ERROR] Seed {seed}, Fold {fold_idx}失败: {e}")
                import traceback
                traceback.print_exc()
                continue

    # 4. 保存结果
    results_df = pd.DataFrame(all_results)

    # 保存结果
    suffix = '_augmented' if augmentation else ''
    output_path = f'outputs/seed_sensitivity_pysr{suffix}.csv'
    results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[E2] PySR Seed敏感性结果已保存: {output_path}")

    return results_df


def plot_seed_sensitivity_boxplot(results_df):
    """
    绘制Seed敏感性箱线图 - 改进版
    使用箱线图 + 每个fold散点 + 总体mean虚线的风格

    Args:
        results_df: Seed敏感性结果DataFrame
    """
    # 设置干净的背景样式
    sns.set_context("paper")
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False

    # 确保 seed 是分类变量，顺序固定
    seed_order = [0, 1, 42, 123, 999]
    df = results_df.copy()
    df["seed"] = pd.Categorical(df["seed"], categories=seed_order, ordered=True)

    # 使用更现代的配色方案
    palette = ["#72BCD4", "#E76F51", "#2A9D8F", "#4C5D8A", "#F4A261"]

    # 创建单个图，只显示F1
    fig, ax = plt.subplots(1, 1, figsize=(6, 5), dpi=150)

    # 箱线图
    sns.boxplot(
        data=df,
        x="seed",
        y="f1_score",
        order=seed_order,
        palette=palette,
        width=0.55,
        linewidth=1,
        fliersize=0,
        ax=ax
    )

    # 添加每个fold的散点
    sns.stripplot(
        data=df,
        x="seed",
        y="f1_score",
        order=seed_order,
        palette=palette,
        size=4,
        alpha=0.75,
        jitter=0.12,
        edgecolor="none",
        ax=ax
    )

    # 添加总体均值虚线
    f1_mean = df["f1_score"].mean()
    ax.axhline(f1_mean, color="gray", linestyle="--", linewidth=1)
    ax.text(
        len(seed_order) - 0.85,
        f1_mean + 0.005,
        f"Mean = {f1_mean:.3f}",
        color="gray",
        fontsize=9
    )

    ax.set_title("PySR Seed Sensitivity: F1 Score", fontsize=12, fontweight='bold')
    ax.set_xlabel("Random Seed", fontsize=11)
    ax.set_ylabel("F1 Score", fontsize=11)
    ax.set_ylim(0.60, 1.00)
    ax.grid(False)

    plt.tight_layout()

    # 保存到figures目录
    output_path = 'InvestmentSR/figures/PySR_Seed_Sensitivity_Boxplot.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[E2] PySR Seed敏感性箱线图已保存: {output_path}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='E2: Seed Sensitivity Analysis')
    parser.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 42, 123, 999],
                       help='Seeds to test')
    parser.add_argument('--n_folds', type=int, default=10, help='Number of folds')
    parser.add_argument('--niterations', type=int, default=100, help='PySR training iterations')
    parser.add_argument('--augmentation', action='store_true',
                       help='Enable data augmentation (classification only)')
    parser.add_argument('--regenerate', action='store_true',
                       help='仅从现有CSV文件重新生成图表，不运行实验')

    args = parser.parse_args()

    # 如果只是重新生成图表
    if args.regenerate:
        regenerate_plot_from_csv('outputs/seed_sensitivity_pysr.csv')
        return

    # 运行PySR Seed敏感性分析
    results_df = run_seed_sensitivity_analysis(
        seeds=args.seeds,
        n_folds=args.n_folds,
        niterations=args.niterations,
        augmentation=args.augmentation
    )

    # 生成箱线图
    if results_df is not None and len(results_df) > 0:
        plot_seed_sensitivity_boxplot(results_df)

        # 打印汇总统计
        print("\n" + "="*70)
        print("Seed敏感性汇总统计")
        print("="*70)

        # 计算每个seed的均值统计
        seed_mean = results_df.groupby('seed')[['f1_score', 'auc_score']].mean()
        print("\n各Seed的10-fold平均F1和AUC:")
        print(seed_mean)

        # 计算seed-level CV（正确的seed敏感性度量）
        f1_seed_cv = seed_mean['f1_score'].std(ddof=1) / seed_mean['f1_score'].mean() * 100
        auc_seed_cv = seed_mean['auc_score'].std(ddof=1) / seed_mean['auc_score'].mean() * 100

        print(f"\nSeed-level F1 CV: {f1_seed_cv:.2f}%")
        print(f"Seed-level AUC CV: {auc_seed_cv:.2f}%")

        # 总体统计（仅供参考）
        f1_overall_mean = results_df['f1_score'].mean()
        f1_overall_std = results_df['f1_score'].std()
        auc_overall_mean = results_df['auc_score'].mean()
        auc_overall_std = results_df['auc_score'].std()

        print(f"\n总体F1分数: {f1_overall_mean:.4f} ± {f1_overall_std:.4f}")
        print(f"总体AUC分数: {auc_overall_mean:.4f} ± {auc_overall_std:.4f}")

        print("\n" + "="*70)
        print("稳定性评估")
        print("="*70)

        if f1_seed_cv < 2:
            print(f"✓ F1 Seed敏感性CV ({f1_seed_cv:.2f}%) < 2% - 结果稳定")
        else:
            print(f"✗ F1 Seed敏感性CV ({f1_seed_cv:.2f}%) >= 2% - 结果不稳定")

        print(f"\n说明: Seed-level CV衡量的是不同随机种子间的模型性能变异，")
        print(f"      而不包括fold划分波动。这是更准确的seed敏感性度量。")

    print("\n[E2] Seed敏感性分析完成！")


def regenerate_plot_from_csv(csv_path='outputs/seed_sensitivity_pysr.csv'):
    """
    从现有CSV文件重新生成图表
    用于更新绘图风格而不需要重新运行实验

    Args:
        csv_path: CSV文件路径
    """
    if not os.path.exists(csv_path):
        print(f"[ERROR] CSV文件不存在: {csv_path}")
        return

    print(f"[E2] 从CSV文件重新生成图表: {csv_path}")
    df = pd.read_csv(csv_path)

    if len(df) > 0:
        plot_seed_sensitivity_boxplot(df)

        # 重新计算并显示统计信息
        seed_mean = df.groupby('seed')[['f1_score', 'auc_score']].mean()
        f1_seed_cv = seed_mean['f1_score'].std(ddof=1) / seed_mean['f1_score'].mean() * 100

        print("\n" + "="*70)
        print("从CSV重新计算的统计信息")
        print("="*70)
        print("各Seed的10-fold平均F1和AUC:")
        print(seed_mean)
        print(f"\nSeed-level F1 CV: {f1_seed_cv:.2f}%")

        if f1_seed_cv < 2:
            print(f"✓ F1 Seed敏感性CV ({f1_seed_cv:.2f}%) < 2% - 结果稳定")
        else:
            print(f"✗ F1 Seed敏感性CV ({f1_seed_cv:.2f}%) >= 2% - 结果不稳定")

        print("\n[SUCCESS] 图表已从CSV文件重新生成！")
    else:
        print("[ERROR] CSV文件为空")


if __name__ == "__main__":
    # 如果命令行参数包含--regenerate，则重新生成图表
    import sys
    if '--regenerate' in sys.argv:
        regenerate_plot_from_csv('outputs/seed_sensitivity_pysr.csv')
    else:
        main()
