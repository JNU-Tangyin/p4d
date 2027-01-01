#!/usr/bin/env python3
"""
投资决策数据集运行脚本
支持分类和回归两种任务类型
"""

import os
import subprocess
import sys

def run_experiment(dataset_name, task_type, description):
    """运行指定数据集和任务类型的实验"""
    print(f"\n{'='*60}")
    print(f"运行 {description}")
    print(f"{'='*60}")

    if task_type == 'regression':
        # 回归任务使用专用脚本
        cmd = [
            sys.executable,
            '-c',
            f'from scripts.regression_experiment import run_calibrated_regression_experiment; '
            f'run_calibrated_regression_experiment(epochs=15, dataset_name="{dataset_name}")'
        ]
    else:
        # 分类任务使用主程序
        cmd = [
            sys.executable,
            'main.py',
            '--dataset', dataset_name,
            '--task_type', task_type,
            '--epochs', '15'
        ]

    try:
        subprocess.run(cmd, check=True)
        print(f"✅ {description} 运行成功")
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} 运行失败: {e}")

def main():
    """主函数"""
    print("投资决策符号回归实验 - 支持分类和回归任务")
    print("="*60)

    # 确保结果目录存在
    os.makedirs('results', exist_ok=True)

    # 运行投资决策分类任务
    run_experiment('investment_decision', 'classification', '项目投资决策预测（分类任务）')

    # 运行投资决策回归任务
    run_experiment('investment_decision_regression', 'regression', '项目预期利润预测（回归任务）')

    print("\n" + "="*60)
    print("所有实验运行完成！")
    print("结果文件保存在 results/ 目录中")
    print("="*60)

if __name__ == "__main__":
    main()