#!/usr/bin/env python3
"""
生成论文所需表格数据
1. 变量统计表（Mean, Std Dev, Range）
2. 训练集/测试集指标对比表
"""

import sys
import os
import json
import pandas as pd
import numpy as np
import pathlib

# 添加项目路径
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))

from src.data_preprocessing import load_and_preprocess_data
from config.datasets_config import DATASETS

# 设置pandas显示选项
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', None)


def generate_variable_statistics():
    """生成变量统计表"""
    print("="*70)
    print("生成变量统计表")
    print("="*70)

    # 直接读取原始Excel数据（不经过预处理）
    df_raw = pd.read_excel('data/项目数据收集表v2.0.xlsx', header=2)
    target_col = '是否应投资该项目'

    # 获取特征列（排除Unnamed列和目标列）
    feature_cols = [col for col in df_raw.columns if col not in [
        'Unnamed: 0', 'Unnamed: 1', 'Unnamed: 2', target_col
    ]]

    # Fold 9表达式涉及的变量: X15 + X19/X18
    variables_of_interest = [15, 19, 18]
    var_names = ['X15', 'X19', 'X18']

    print(f"\n[表达式] X15 + X19/X18 (Fold 9)")
    print(f"\n[变量统计表 - 原始数据]")

    stats_data = []
    for var_idx, var_name in zip(variables_of_interest, var_names):
        if var_idx < len(feature_cols):
            col_name = feature_cols[var_idx]
            var_data = df_raw[col_name].values

            stats_data.append({
                'Variable': var_name,
                'Feature Name': col_name,
                'Mean': f"{np.mean(var_data):.4f}",
                'Std Dev': f"{np.std(var_data):.4f}",
                'Min': f"{np.min(var_data):.4f}",
                'Max': f"{np.max(var_data):.4f}",
                'Range': f"[{np.min(var_data):.4f}, {np.max(var_data):.4f}]"
            })

    df_stats = pd.DataFrame(stats_data)
    print(df_stats.to_string(index=False))

    # 保存CSV
    output_dir = f'results/investment_decision'
    os.makedirs(output_dir, exist_ok=True)

    csv_path = f'{output_dir}/variable_statistics_table.csv'
    df_stats.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[保存] {csv_path}")

    return df_stats


def generate_train_test_comparison():
    """生成训练集和测试集指标对比表"""
    print("\n" + "="*70)
    print("生成训练集/测试集指标对比表")
    print("="*70)

    # 加载实验结果
    results_path = 'results/investment_decision/experiment_results_10fold.json'

    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 提取所有fold的训练集和测试集指标
    train_metrics = []
    test_metrics = []

    for fold in data['all_fold_results']:
        # 排除失败的fold（F1=0）
        if fold['test_metrics']['f1_score'] > 0:
            train_metrics.append(fold['train_metrics'])
            test_metrics.append(fold['test_metrics'])

    # 计算统计量
    metric_keys = ['f1_score', 'precision', 'recall', 'accuracy', 'auc_score', 'ks_score']

    comparison_data = []
    for key in metric_keys:
        train_values = [m[key] for m in train_metrics if key in m]
        test_values = [m[key] for m in test_metrics if key in m]

        if train_values and test_values:
            train_mean = np.mean(train_values)
            train_std = np.std(train_values)
            test_mean = np.mean(test_values)
            test_std = np.std(test_values)

            comparison_data.append({
                '指标': key.upper(),
                '训练集': f"{train_mean:.4f} ± {train_std:.4f}",
                '测试集': f"{test_mean:.4f} ± {test_std:.4f}",
                '样本数': len(train_values)
            })

    df_comparison = pd.DataFrame(comparison_data)
    print(f"\n[训练集 vs 测试集指标对比] 基于{len(train_metrics)}个成功fold")
    print(df_comparison.to_string(index=False))

    # 保存CSV
    output_dir = f'results/investment_decision'
    csv_path = f'{output_dir}/train_test_comparison.csv'
    df_comparison.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[保存] {csv_path}")

    return df_comparison


def generate_fold_details():
    """生成每个fold的详细结果"""
    print("\n" + "="*70)
    print("生成每个fold的详细结果")
    print("="*70)

    # 加载实验结果
    results_path = 'results/investment_decision/experiment_results_10fold.json'

    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 提取所有fold的训练集和测试集指标
    fold_details = []

    metric_keys = ['f1_score', 'precision', 'recall', 'accuracy', 'auc_score', 'ks_score']

    for fold in data['all_fold_results']:
        fold_num = fold['global_fold']
        expr = fold['expression']

        # 构建fold详情
        detail = {
            'Fold': fold_num,
            '表达式': expr,
            '状态': '成功' if fold['test_metrics']['f1_score'] > 0 else '失败'
        }

        # 添加训练集指标
        for key in metric_keys:
            if key in fold['train_metrics']:
                detail[f'训练_{key}'] = f"{fold['train_metrics'][key]:.4f}"

        # 添加测试集指标
        for key in metric_keys:
            if key in fold['test_metrics']:
                detail[f'测试_{key}'] = f"{fold['test_metrics'][key]:.4f}"

        fold_details.append(detail)

    df_details = pd.DataFrame(fold_details)

    # 只显示成功的fold
    df_success = df_details[df_details['状态'] == '成功']
    print(f"\n[成功Fold详情] 共{len(df_success)}个")
    print(df_success.to_string(index=False))

    # 保存CSV
    output_dir = f'results/investment_decision'
    csv_path = f'{output_dir}/fold_details_train_test.csv'
    df_details.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[保存] {csv_path}")

    return df_details


def generate_expression_summary():
    """生成表达式汇总表"""
    print("\n" + "="*70)
    print("生成表达式汇总表")
    print("="*70)

    # 加载实验结果
    results_path = 'results/investment_decision/experiment_results_10fold.json'

    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 表达式统计
    expressions = []
    for fold in data['all_fold_results']:
        expressions.append({
            'Fold': fold['global_fold'],
            '表达式': fold['expression'],
            'F1': fold['test_metrics']['f1_score'],
            'Accuracy': fold['test_metrics']['accuracy'],
            'AUC': fold['test_metrics']['auc_score']
        })

    df_expr = pd.DataFrame(expressions)
    print(f"\n[10-fold表达式汇总]")
    print(df_expr.to_string(index=False))

    # 按F1排序
    df_expr_sorted = df_expr.sort_values('F1', ascending=False)
    print(f"\n[按F1排序]")
    print(df_expr_sorted.to_string(index=False))

    # 保存CSV
    output_dir = f'results/investment_decision'
    csv_path = f'{output_dir}/expression_summary.csv'
    df_expr_sorted.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"\n[保存] {csv_path}")

    return df_expr_sorted


def main():
    """主函数"""
    print("\n" + "="*70)
    print("论文表格数据生成工具")
    print("="*70)

    try:
        # 1. 变量统计表
        df_stats = generate_variable_statistics()

        # 2. 训练集/测试集对比表
        df_comparison = generate_train_test_comparison()

        # 3. Fold详细结果
        df_details = generate_fold_details()

        # 4. 表达式汇总
        df_expr = generate_expression_summary()

        print("\n" + "="*70)
        print("完成！生成的文件:")
        print("="*70)
        print("1. results/investment_decision/variable_statistics_table.csv - 变量统计表")
        print("2. results/investment_decision/train_test_comparison.csv - 训练/测试对比")
        print("3. results/investment_decision/fold_details_train_test.csv - Fold详情")
        print("4. results/investment_decision/expression_summary.csv - 表达式汇总")
        print("="*70)

        return True

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] 所有表格已生成！")
    else:
        print("\n[ERROR] 生成失败")
