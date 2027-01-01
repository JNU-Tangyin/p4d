#!/usr/bin/env python3
"""
纯回归任务实验脚本

此脚本包含一个可复用的函数 `run_regression_experiment`，
该函数封装了完整的回归实验流程。
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json

# 添加项目根目录到Python路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from src.data_preprocessing import load_and_preprocess_data, split_data
from sklearn.preprocessing import StandardScaler
from src.evaluation import get_regression_metrics
from sklearn.linear_model import LinearRegression

# 导入E1的SRMethodAdapter
from experiments.E1_sr_comparison import SRMethodAdapter

def run_regression_experiment(epochs=15, test_size=0.2, random_state=0, dataset_name=None, augmentation=False):
    """执行完整的回归实验流程"""
    print("=" * 60)
    print("开始纯回归任务实验...")
    print("=" * 60)

    # --- 1. 数据加载和准备 ---
    print("\n[步骤1] 加载和准备数据...")

    # 与0c8964b版本保持一致：使用固定的数据集配置
    if dataset_name is None:
        dataset_name = 'investment_decision'
    target_column = '预期利润额（万元）'
    task_type = 'regression'

    # 加载数据，不进行全局标准化（apply_scaling=False）
    X, y, _, _ = load_and_preprocess_data(
        dataset_name=dataset_name,
        target_column=target_column,
        task_type=task_type,
        apply_scaling=False,  # 不在全局进行标准化
        augmentation=augmentation  # 支持数据增强
    )
    print(f"[INFO] 数据加载完成，未进行全局标准化")

    # 分割数据
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, random_state=random_state)
    print(f"[INFO] 数据分割完成: 训练集={X_train.shape}, 测试集={X_test.shape}")

    # 在训练集上fit标准化器，然后应用到测试集（避免数据泄漏）
    print(f"[步骤1.1] 在训练集上fit StandardScaler...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # 在训练集上fit
    X_test_scaled = scaler.transform(X_test)        # 用训练参数transform测试集
    print(f"[INFO] 标准化完成（使用StandardScaler，与E4保持一致）")

    print(f"数据准备完成。目标变量: {target_column}")

    # --- 2. 模型训练 (使用E1的SRMethodAdapter) ---
    print("\n[步骤2] 符号回归模型训练 (回归任务，使用E1 SRMethodAdapter)...")
    print(f"  使用niterations={epochs} (与E1保持一致)")

    # 使用E1的SRMethodAdapter，method='pysr'
    model = SRMethodAdapter(method='pysr', seed=random_state, epochs=epochs)

    # SRMethodAdapter需要 (features x samples) 格式的输入
    X_train_transposed = X_train_scaled.T

    print(f"  输入数据形状: {X_train_transposed.shape} (features x samples)")

    # 训练模型
    expression = model.fit(
        X_train_transposed, y_train,
        X_names=[f'x{i}' for i in range(X_train_transposed.shape[0])],
        y_name="y"
    )

    clean_expression = model.get_expression()
    print(f"\n[结果] 发现的最佳利润预测公式: {clean_expression}")

    # --- 3. 模型评估 ---
    print("\n[步骤3] 模型评估...")

    # PySR回归直接使用model.model.predict (不需要sigmoid转换)
    # PySR需要 (samples x features) 格式的输入
    y_train_sr_pred = model.model.predict(X_train_scaled)
    y_test_sr_pred = model.model.predict(X_test_scaled)

    # 处理NaN/Inf
    y_train_sr_pred = np.nan_to_num(y_train_sr_pred, nan=0.0, posinf=1e6, neginf=-1e6)
    y_test_sr_pred = np.nan_to_num(y_test_sr_pred, nan=0.0, posinf=1e6, neginf=-1e6)

    # 评估指标
    test_metrics = get_regression_metrics(y_test, y_test_sr_pred)
    print("Test Set:")
    for name, value in test_metrics.items():
        print(f"  {name}: {value:.4f}")
    print("=" * 40)

    # --- 4. 绘制诊断图 ---
    print("--- 正在生成诊断图 ---")
    results_dir = os.path.join(PROJECT_ROOT, 'results') # 现在直接指向results根目录
    plot_save_path = os.path.join(results_dir, 'regression_actual_vs_pred.png')
    os.makedirs(results_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 10))
    ax.scatter(y_test_sr_pred, y_test, alpha=0.7, label='Data Points (Predicted vs Actual)')
    min_val = min(np.min(y_test_sr_pred), np.min(y_test)) * 0.9
    max_val = max(np.max(y_test_sr_pred), np.max(y_test)) * 1.1
    ax.set_xlim([min_val, max_val])
    ax.set_ylim([min_val, max_val])
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Fit (y=x)')
    ax.set_xlabel("Predicted Values", fontsize=12)
    ax.set_ylabel("Actual Values", fontsize=12)
    ax.set_title("Actual vs. Predicted Values for Regression Diagnosis", fontsize=14)
    ax.legend(loc='upper left')
    ax.grid(True)
    ax.set_aspect('equal', adjustable='box')
    plt.savefig(plot_save_path, dpi=300)
    print(f"诊断图已保存到: {plot_save_path}")

    # --- 5. 保存结果 ---
    print("\n[步骤4] 保存回归实验结果...")
    results = {
        'best_expression': str(clean_expression),
        'test_metrics': test_metrics
    }
    save_path = os.path.join(results_dir, 'regression_experiment_results.json')
    def default_serializer(o):
        if isinstance(o, (np.number, np.bool_)):
            return o.item()
        raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")
    with open(save_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=4, default=default_serializer)
    print(f"结果已保存到: {save_path}")

    print("\n" + "=" * 60)
    print("纯回归任务实验完成！")
    print("=" * 60)

    return results

def main():
    """主函数，用于直接运行此脚本"""
    run_regression_experiment(epochs=15)

if __name__ == "__main__":
    main()