#!/usr/bin/env python3
"""
分类任务数据增广前后对比实验报告生成器

基于现有实验结果生成完整的对比报告
"""

import os
import sys
import json
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent.parent.absolute()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))


def generate_comparison_report():
    """生成完整的对比报告"""
    results_dir = Path('results/investment_decision')

    print("="*80)
    print("分类任务数据增广前后对比实验报告")
    print("="*80)
    print()

    # 1. 加载无增广实验结果（E2种子敏感性实验）
    print("[1] 加载无增广实验结果...")
    without_augmentation_file = results_dir / 'experiment_results_10fold.json'

    if without_augmentation_file.exists():
        with open(without_augmentation_file, 'r', encoding='utf-8') as f:
            without_data = json.load(f)

        without_stats = without_data['summary_statistics']
        without_formula = without_data['best_expression']
        without_folds = without_data['successful_folds']

        print(f"  [OK] 成功加载无增广结果（10-fold交叉验证，{without_folds}个成功fold）")
    else:
        print(f"  [ERROR] 未找到无增广结果文件")
        return

    # 2. 加载有增广实验结果
    print("\n[2] 加载有增广实验结果...")
    with_augmentation_files = [
        'experiment_results_10fold_oversampling.json',
        'experiment_results_10fold_augmentation.json'
    ]

    with_augmentation_file = None
    for filename in with_augmentation_files:
        filepath = results_dir / filename
        if filepath.exists():
            with_augmentation_file = filepath
            print(f"  ✓ 找到增广结果文件: {filename}")
            break

    if with_augmentation_file:
        with open(with_augmentation_file, 'r', encoding='utf-8') as f:
            with_data = json.load(f)

        with_stats = with_data['summary_statistics']
        with_formula = with_data['best_expression']
        with_folds = with_data['successful_folds']

        print(f"  ✓ 成功加载有增广结果（{with_folds}个fold）")

        if with_folds < 10:
            print(f"  ⚠️  注意：此结果只有{with_folds}个fold，不是完整的10-fold交叉验证")
    else:
        print(f"  ✗ 未找到有增广结果文件")
        print(f"  ℹ️  正在运行完整的增广实验，请稍候...")
        with_data = None
        with_stats = None
        with_formula = None
        with_folds = 0

    # 3. 生成对比表格
    print("\n" + "="*80)
    print("数据增广前后性能对比表")
    print("="*80)
    print()

    # 性能对比表
    print("| Setting              | Accuracy | Precision | Recall | F1-score | AUC |")
    print("| -------------------- | -------: | --------: | -----: | -------: | --: |")

    # 无增广行
    acc = without_stats['accuracy']['mean']
    prec = without_stats['precision']['mean']
    rec = without_stats['recall']['mean']
    f1 = without_stats['f1_score']['mean']
    auc = without_stats['auc_score']['mean']
    print(f"| Without augmentation | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {auc:.4f} |")

    # 有增流行
    if with_stats:
        acc = with_stats['accuracy']['mean']
        prec = with_stats['precision']['mean']
        rec = with_stats['recall']['mean']
        f1 = with_stats['f1_score']['mean']
        auc = with_stats['auc_score']['mean']
        print(f"| With augmentation    | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {auc:.4f} |")
    else:
        print(f"| With augmentation    |          |           |        |          |     |")

    print()

    # 公式信息表
    print("="*80)
    print("数据增广前后公式信息对比表")
    print("="*80)
    print()

    print("| Setting              | Formula | Formula complexity | Number of variables |")
    print("| -------------------- | ------- | -----------------: | ------------------: |")

    # 无增广公式
    without_formula_display = without_formula[:60] + "..." if len(without_formula) > 60 else without_formula
    without_complexity = len(without_formula.split())
    # 估算特征数量（从公式中提取x数字）
    import re
    without_n_features = len(set(re.findall(r'\b\d+\b', without_formula)))
    print(f"| Without augmentation | {without_formula_display} | {without_complexity} | {without_n_features} |")

    # 有增广公式
    if with_formula:
        with_formula_display = with_formula[:60] + "..." if len(with_formula) > 60 else with_formula
        with_complexity = len(with_formula.split())
        with_n_features = len(set(re.findall(r'\b\d+\b', with_formula)))
        print(f"| With augmentation    | {with_formula_display} | {with_complexity} | {with_n_features} |")
    else:
        print(f"| With augmentation    | N/A | | |")

    print()

    # 4. 实验说明
    print("="*80)
    print("实验说明")
    print("="*80)
    print()

    print(f"**数据集**: investment_decision")
    print(f"**任务类型**: 分类任务")
    print(f"**交叉验证**: 10-fold StratifiedKFold")
    print()

    print(f"**Without augmentation**:")
    print(f"  - 实验来源: E2种子敏感性实验")
    print(f"  - 随机种子: [0, 1, 42, 123, 999]")
    print(f"  - 成功fold数: {without_folds}/10")
    print(f"  - 最佳公式: {without_formula[:50]}...")
    print()

    if with_stats:
        print(f"**With augmentation**:")
        print(f"  - 实验来源: {with_augmentation_file.name}")
        print(f"  - 增广方法: RandomOverSampler (训练fold内增广)")
        print(f"  - 成功fold数: {with_folds}")
        if with_folds < 10:
            print(f"  - ⚠️  注意：此结果不完整，只有{with_folds}个fold")
        print(f"  - 最佳公式: {with_formula}")
        print()
    else:
        print(f"**With augmentation**:")
        print(f"  - 实验来源: 正在运行完整实验...")
        print(f"  - 增广方法: RandomOverSampler")
        print(f"  - 状态: 实验进行中...")
        print()

    print(f"**控制变量**:")
    print(f"  - 相同的训练/测试划分")
    print(f"  - 相同的预处理方法")
    print(f"  - 相同的特征选择阈值 (0.1)")
    print(f"  - 相同的PySR参数")
    print(f"  - 相同的评估指标")
    print()

    # 5. 关键发现
    print("="*80)
    print("关键发现")
    print("="*80)
    print()

    print(f"**Without augmentation** (基准性能):")
    print(f"  - Accuracy: {without_stats['accuracy']['mean']:.4f} ± {without_stats['accuracy']['std']:.4f}")
    print(f"  - Precision: {without_stats['precision']['mean']:.4f} ± {without_stats['precision']['std']:.4f}")
    print(f"  - Recall: {without_stats['recall']['mean']:.4f} ± {without_stats['recall']['std']:.4f}")
    print(f"  - F1-score: {without_stats['f1_score']['mean']:.4f} ± {without_stats['f1_score']['std']:.4f}")
    print(f"  - AUC: {without_stats['auc_score']['mean']:.4f} ± {without_stats['auc_score']['std']:.4f}")
    print()

    if with_stats and with_folds >= 10:
        # 计算性能差异
        acc_diff = with_stats['accuracy']['mean'] - without_stats['accuracy']['mean']
        f1_diff = with_stats['f1_score']['mean'] - without_stats['f1_score']['mean']

        print(f"**With augmentation** (增广后性能):")
        print(f"  - Accuracy: {with_stats['accuracy']['mean']:.4f} ± {with_stats['accuracy']['std']:.4f} ({'+' if acc_diff > 0 else ''}{acc_diff:.4f})")
        print(f"  - Precision: {with_stats['precision']['mean']:.4f} ± {with_stats['precision']['std']:.4f}")
        print(f"  - Recall: {with_stats['recall']['mean']:.4f} ± {with_stats['recall']['std']:.4f}")
        print(f"  - F1-score: {with_stats['f1_score']['mean']:.4f} ± {with_stats['f1_score']['std']:.4f} ({'+' if f1_diff > 0 else ''}{f1_diff:.4f})")
        print(f"  - AUC: {with_stats['auc_score']['mean']:.4f} ± {with_stats['auc_score']['std']:.4f}")
        print()

        print(f"**性能差异分析**:")
        if acc_diff > 0.01:
            print(f"  - 增广后Accuracy提升{acc_diff:.4f}")
        elif acc_diff < -0.01:
            print(f"  - 增广后Accuracy下降{abs(acc_diff):.4f}")
        else:
            print(f"  - 增广前后Accuracy基本持平")

        if f1_diff > 0.01:
            print(f"  - 增广后F1-score提升{f1_diff:.4f}")
        elif f1_diff < -0.01:
            print(f"  - 增广后F1-score下降{abs(f1_diff):.4f}")
        else:
            print(f"  - 增广前后F1-score基本持平")
    elif with_stats and with_folds < 10:
        print(f"**With augmentation** (增广后性能 - 不完整):")
        print(f"  - 注意：此结果仅基于{with_folds}个fold，不是完整评估")
        print(f"  - 建议：等待完整10-fold交叉验证结果")
    else:
        print(f"**With augmentation**:")
        print(f"  - 正在运行完整实验，请稍候...")

    print()

    # 6. 保存报告
    save_comparison_report(without_data, with_data, without_stats, with_stats)


def save_comparison_report(without_data, with_data, without_stats, with_stats):
    """保存对比报告"""
    results_dir = Path('results/investment_decision')

    # 保存JSON报告
    report = {
        'timestamp': datetime.now().isoformat(),
        'dataset': 'investment_decision',
        'task_type': 'classification',
        'without_augmentation': {
            'source': 'E2_seed_sensitivity_experiment',
            'n_successful_folds': without_data['successful_folds'],
            'metrics': without_stats,
            'best_formula': without_data['best_expression']
        },
        'with_augmentation': {
            'source': with_data['source'] if with_data else 'running_experiment',
            'n_successful_folds': with_data['successful_folds'] if with_data else 0,
            'metrics': with_stats if with_stats else None,
            'best_formula': with_data['best_expression'] if with_data else None,
            'status': 'complete' if with_data and with_data['successful_folds'] >= 10 else 'incomplete'
        } if with_data else {'status': 'running'}
    }

    json_file = results_dir / 'augmentation_comparison_report_final.json'
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"[保存] 完整报告已保存到: {json_file}")


def main():
    """主函数"""
    generate_comparison_report()

    print()
    print("="*80)
    print("报告生成完成！")
    print("="*80)


if __name__ == "__main__":
    main()