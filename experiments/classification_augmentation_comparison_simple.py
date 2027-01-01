#!/usr/bin/env python3
"""
分类任务数据增广前后对比实验（简化版）

基于现有的E2种子敏感性实验结果，比较数据增广前后的性能差异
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


def load_existing_results():
    """加载现有的实验结果"""
    results_dir = PROJECT_ROOT / 'results' / 'investment_decision'

    all_results = {
        'without_augmentation': [],
        'with_augmentation': []
    }

    # 1. 加载无增广实验结果（使用E2的结果）
    print("[加载] 正在加载无增广实验结果（E2种子敏感性实验）...")

    try:
        e2_results_file = results_dir / 'experiment_results_10fold.json'
        if e2_results_file.exists():
            with open(e2_results_file, 'r', encoding='utf-8') as f:
                e2_results = json.load(f)

            print(f"[成功] 加载了E2实验结果: {e2_results_file}")

            # 提取关键指标
            if 'summary_statistics' in e2_results:
                stats = e2_results['summary_statistics']

                # 构造无增广结果
                without_result = {
                    'setting': 'Without augmentation',
                    'source': 'E2 seed sensitivity experiment',
                    'metrics': {
                        'accuracy': stats.get('accuracy', {'mean': 0, 'std': 0}),
                        'precision': stats.get('precision', {'mean': 0, 'std': 0}),
                        'recall': stats.get('recall', {'mean': 0, 'std': 0}),
                        'f1_score': stats.get('f1_score', {'mean': 0, 'std': 0}),
                        'auc_score': stats.get('auc_score', {'mean': 0, 'std': 0})
                    },
                    'formula_info': {
                        'best_expression': e2_results.get('best_expression', 'N/A'),
                        'n_selected_features': len(e2_results.get('selected_features', []))
                    }
                }

                all_results['without_augmentation'].append(without_result)
                print(f"[提取] 无增广指标提取成功")
                print(f"  - Accuracy: {without_result['metrics']['accuracy']['mean']:.4f}")
                print(f"  - F1-score: {without_result['metrics']['f1_score']['mean']:.4f}")
        else:
            print(f"[未找到] E2实验结果文件: {e2_results_file}")

    except Exception as e:
        print(f"[错误] 加载E2结果失败: {e}")

    # 2. 加载有增广实验结果
    print("\n[加载] 正在加载有增广实验结果...")

    # 查找所有可能的增广实验结果文件
    possible_files = [
        'experiment_results_10fold_oversampling.json',
        'experiment_results_10fold_augmentation.json',
        'augmentation_results.json'
    ]

    for filename in possible_files:
        filepath = results_dir / filename
        if filepath.exists():
            print(f"[找到] 增广实验结果文件: {filename}")
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    aug_results = json.load(f)

                # 提取关键指标
                if 'summary_statistics' in aug_results:
                    stats = aug_results['summary_statistics']

                    # 构造有增广结果
                    with_result = {
                        'setting': 'With augmentation',
                        'source': filename,
                        'metrics': {
                            'accuracy': stats.get('accuracy', {'mean': 0, 'std': 0}),
                            'precision': stats.get('precision', {'mean': 0, 'std': 0}),
                            'recall': stats.get('recall', {'mean': 0, 'std': 0}),
                            'f1_score': stats.get('f1_score', {'mean': 0, 'std': 0}),
                            'auc_score': stats.get('auc_score', {'mean': 0, 'std': 0})
                        },
                        'formula_info': {
                            'best_expression': aug_results.get('best_expression', 'N/A'),
                            'n_selected_features': len(aug_results.get('selected_features', []))
                        }
                    }

                    all_results['with_augmentation'].append(with_result)
                    print(f"[提取] 有增广指标提取成功")
                    print(f"  - Accuracy: {with_result['metrics']['accuracy']['mean']:.4f}")
                    print(f"  - F1-score: {with_result['metrics']['f1_score']['mean']:.4f}")
                    break
            except Exception as e:
                print(f"[错误] 解析{filename}失败: {e}")

    if not all_results['with_augmentation']:
        print("[警告] 未找到有增广实验结果")

    return all_results


def generate_comparison_report(all_results):
    """生成对比报告"""
    print("\n" + "="*80)
    print("数据增广前后性能对比报告")
    print("="*80 + "\n")

    # 性能对比表
    print("| Setting              | Accuracy | Precision | Recall | F1-score | AUC |")
    print("| -------------------- | -------: | --------: | -----: | -------: | --: |")

    if all_results['without_augmentation']:
        metrics = all_results['without_augmentation'][0]['metrics']
        acc = metrics['accuracy']['mean']
        prec = metrics['precision']['mean']
        rec = metrics['recall']['mean']
        f1 = metrics['f1_score']['mean']
        auc = metrics['auc_score']['mean']
        print(f"| Without augmentation | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {auc:.4f} |")
    else:
        print("| Without augmentation |          |           |        |          |     |")

    if all_results['with_augmentation']:
        metrics = all_results['with_augmentation'][0]['metrics']
        acc = metrics['accuracy']['mean']
        prec = metrics['precision']['mean']
        rec = metrics['recall']['mean']
        f1 = metrics['f1_score']['mean']
        auc = metrics['auc_score']['mean']
        print(f"| With augmentation    | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {auc:.4f} |")
    else:
        print("| With augmentation    |          |           |        |          |     |")

    print("\n" + "="*80)
    print("数据增广前后公式信息对比表")
    print("="*80 + "\n")

    # 公式信息表
    print("| Setting              | Formula | Formula complexity | Number of variables |")
    print("| -------------------- | ------- | -----------------: | ------------------: |")

    if all_results['without_augmentation']:
        formula_info = all_results['without_augmentation'][0]['formula_info']
        formula = formula_info['best_expression']
        # 截断过长的公式
        if len(formula) > 50:
            formula = formula[:50] + "..."
        n_features = formula_info['n_selected_features']
        complexity = len(formula.split())
        print(f"| Without augmentation | {formula} | {complexity} | {n_features} |")
    else:
        print("| Without augmentation | N/A     |                  |                  |")

    if all_results['with_augmentation']:
        formula_info = all_results['with_augmentation'][0]['formula_info']
        formula = formula_info['best_expression']
        # 截断过长的公式
        if len(formula) > 50:
            formula = formula[:50] + "..."
        n_features = formula_info['n_selected_features']
        complexity = len(formula.split())
        print(f"| With augmentation    | {formula} | {complexity} | {n_features} |")
    else:
        print("| With augmentation    | N/A     |                  |                  |")

    print("\n")


def save_comparison_results(all_results):
    """保存对比结果"""
    results_dir = Path('results/investment_decision')
    results_dir.mkdir(parents=True, exist_ok=True)

    # 保存JSON
    json_file = results_dir / 'augmentation_comparison_simple.json'
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"[保存] 完整结果已保存到: {json_file}")

    # 保存Markdown报告
    md_file = results_dir / 'augmentation_comparison_simple.md'
    generate_markdown_report(all_results, md_file)

    print(f"[保存] Markdown报告已保存到: {md_file}")


def generate_markdown_report(all_results, output_file):
    """生成Markdown报告"""
    md_content = """# 数据增广前后对比实验报告

## 实验说明

本报告基于现有的实验结果，比较分类任务在数据增广前后的性能差异。

## 性能对比表

| Setting              | Accuracy | Precision | Recall | F1-score | AUC |
| -------------------- | -------: | --------: | -----: | -------: | --: |
"""

    if all_results['without_augmentation']:
        metrics = all_results['without_augmentation'][0]['metrics']
        source = all_results['without_augmentation'][0]['source']
        acc = metrics['accuracy']['mean']
        prec = metrics['precision']['mean']
        rec = metrics['recall']['mean']
        f1 = metrics['f1_score']['mean']
        auc = metrics['auc_score']['mean']
        md_content += f"| Without augmentation | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {auc:.4f} |\n"
    else:
        md_content += "| Without augmentation | N/A | | | | |\n"

    if all_results['with_augmentation']:
        metrics = all_results['with_augmentation'][0]['metrics']
        source = all_results['with_augmentation'][0]['source']
        acc = metrics['accuracy']['mean']
        prec = metrics['precision']['mean']
        rec = metrics['recall']['mean']
        f1 = metrics['f1_score']['mean']
        auc = metrics['auc_score']['mean']
        md_content += f"| With augmentation    | {acc:.4f} | {prec:.4f} | {rec:.4f} | {f1:.4f} | {auc:.4f} |\n"
    else:
        md_content += "| With augmentation    | N/A | | | | |\n"

    md_content += """

## 公式信息对比表

| Setting              | Formula | Formula complexity | Number of variables |
| -------------------- | ------- | -----------------: | ------------------: |
"""

    if all_results['without_augmentation']:
        formula_info = all_results['without_augmentation'][0]['formula_info']
        formula = formula_info['best_expression']
        if len(formula) > 60:
            formula = formula[:60] + "..."
        n_features = formula_info['n_selected_features']
        complexity = len(formula.split())
        md_content += f"| Without augmentation | `{formula}` | {complexity} | {n_features} |\n"
    else:
        md_content += "| Without augmentation | N/A | | |\n"

    if all_results['with_augmentation']:
        formula_info = all_results['with_augmentation'][0]['formula_info']
        formula = formula_info['best_expression']
        if len(formula) > 60:
            formula = formula[:60] + "..."
        n_features = formula_info['n_selected_features']
        complexity = len(formula.split())
        md_content += f"| With augmentation    | `{formula}` | {complexity} | {n_features} |\n"
    else:
        md_content += "| With augmentation    | N/A | | |\n"

    md_content += f"""

## 数据来源

"""

    if all_results['without_augmentation']:
        md_content += f"- **无增广**: {all_results['without_augmentation'][0]['source']}\n"

    if all_results['with_augmentation']:
        md_content += f"- **有增广**: {all_results['with_augmentation'][0]['source']}\n"

    md_content += f"""

## 生成时间

{datetime.now().isoformat()}
"""

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(md_content)


def main():
    """主函数"""
    print("\n" + "="*80)
    print("分类任务数据增广前后对比实验（基于现有结果）")
    print("="*80 + "\n")

    # 加载现有结果
    all_results = load_existing_results()

    # 生成对比报告
    generate_comparison_report(all_results)

    # 保存结果
    save_comparison_results(all_results)

    print("\n" + "="*80)
    print("实验完成！")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
