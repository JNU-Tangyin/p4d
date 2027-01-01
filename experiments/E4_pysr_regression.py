"""
E4: PySR回归实验（基于E1 SRMethodAdapter）
复现E4 PySR版本的R²=0.946效果
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import load_and_preprocess_data, split_data
from src.evaluation import get_regression_metrics


# 导入E1的SRMethodAdapter
from experiments.E1_sr_comparison import SRMethodAdapter


def run_pysr_regression_experiment(random_state=42, niterations=100, augmentation=False):
    """
    运行PySR回归实验（完全复现E4 PySR版本）

    Args:
        random_state: 随机种子（默认42）
        niterations: PySR训练迭代次数（默认100，与E1一致）
        augmentation: 是否启用数据增强（默认False）

    Returns:
        results: 包含所有评估指标的字典
    """
    print(f"\n{'='*70}")
    print("E4: PySR回归实验（基于E1 SRMethodAdapter）")
    print(f"{'='*70}")
    print(f"Random Seed: {random_state}")
    print(f"niterations: {niterations}")
    print(f"Augmentation: {augmentation}")
    print(f"{'='*70}\n")

    # ========== 1. 数据加载 ==========
    print("[步骤1] 加载回归数据集...")
    dataset_name = 'investment_decision'
    target_column = '预期利润额（万元）'
    task_type = 'regression'

    X, y, _, _ = load_and_preprocess_data(
        dataset_name=dataset_name,
        target_column=target_column,
        task_type=task_type,
        apply_scaling=False,  # 不在全局进行标准化
        augmentation=augmentation  # 支持数据增强
    )

    print(f"数据加载完成: X={X.shape}, y={y.shape}")
    print(f"目标y范围: {y.min():.2f} - {y.max():.2f}")

    # ========== 2. 数据分割（与E4保持一致） ==========
    print("\n[步骤2] 数据分割...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state
    )
    print(f"训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"测试集: X={X_test.shape}, y={y_test.shape}")

    # ========== 3. 标准化（使用StandardScaler，与E4 PySR版本一致） ==========
    print("\n[步骤3] 标准化（使用StandardScaler）...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print("标准化完成")

    # ========== 4. PySR模型训练 ==========
    print("\n[步骤4] 训练PySR模型...")

    # 使用E1的SRMethodAdapter，method='pysr'
    # 注意：SRMethodAdapter会自动将数据转换为PySR需要的格式
    model = SRMethodAdapter(method='pysr', seed=random_state, epochs=niterations)

    # SRMethodAdapter需要 (features x samples) 格式的输入
    # 所以需要转置
    X_train_transposed = X_train_scaled.T
    X_test_transposed = X_test_scaled.T

    print(f"  输入数据形状: {X_train_transposed.shape} (features x samples)")

    # 训练模型
    expression = model.fit(
        X_train_transposed, y_train,
        X_names=[f'x{i}' for i in range(X_train_transposed.shape[0])],
        y_name="y"
    )

    clean_expr = model.get_expression()
    print(f"  学习到的表达式: {clean_expr}")

    # ========== 5. 预测 ==========
    print("\n[步骤5] 模型预测...")

    # PySR回归直接使用predict（不需要sigmoid转换）
    # 注意：SRMethodAdapter的predict_proba对PySR会应用sigmoid
    # 所以我们需要直接使用model.model.predict
    y_train_sr_raw = model.model.predict(X_train_scaled)  # PySR需要 (samples x features)
    y_test_sr_raw = model.model.predict(X_test_scaled)

    # 处理NaN/Inf
    y_train_sr_raw = np.nan_to_num(y_train_sr_raw, nan=0.0, posinf=1e6, neginf=-1e6)
    y_test_sr_raw = np.nan_to_num(y_test_sr_raw, nan=0.0, posinf=1e6, neginf=-1e6)

    print(f"  预测值范围: [{y_test_sr_raw.min():.2f}, {y_test_sr_raw.max():.2f}]")

    # ========== 6. 评估 ==========
    print("\n[步骤6] 模型评估...")

    # SR_raw
    metrics_sr_raw = get_regression_metrics(y_test, y_test_sr_raw)

    # ========== 7. 输出结果 ==========
    print("\n" + "="*70)
    print("PySR回归实验结果")
    print("="*70)

    print("\n--- SR_raw ---")
    print(f"  R-squared: {metrics_sr_raw['R-squared']:.4f}")
    print(f"  RMSE: {metrics_sr_raw['RMSE']:.4f}")
    print(f"  MAE: {metrics_sr_raw['MAE']:.4f}")

    print("\n" + "="*70)

    # ========== 8. 与E4目标对比 ==========
    target_r2 = 0.946
    actual_r2 = metrics_sr_raw['R-squared']

    print(f"\n与E4 PySR版本对比:")
    print(f"  目标 R²: {target_r2:.4f}")
    print(f"  实际 R²: {actual_r2:.4f}")
    print(f"  差异: {abs(actual_r2 - target_r2):.4f}")

    if actual_r2 >= target_r2 * 0.9:  # 允许10%的误差
        print(f"  ✅ 成功复现E4 PySR版本效果！")
    else:
        print(f"  ❌ 未能完全复现E4 PySR版本效果")

    print("="*70)

    # 返回结果
    results = {
        'expression': clean_expr,
        'sr_raw': {
            'r2': metrics_sr_raw['R-squared'],
            'rmse': metrics_sr_raw['RMSE'],
            'mae': metrics_sr_raw['MAE']
        },
        'target_r2': target_r2,
        'actual_r2': actual_r2,
        'is_successful': actual_r2 >= target_r2 * 0.9
    }

    return results


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='E4: PySR Regression Experiment (E1 SRMethodAdapter)')
    parser.add_argument('--random_state', type=int, default=42, help='Random seed (default: 42)')
    parser.add_argument('--niterations', type=int, default=100, help='PySR niterations (default: 100)')
    parser.add_argument('--augmentation', action='store_true', help='Enable data augmentation')

    args = parser.parse_args()

    # 运行实验
    results = run_pysr_regression_experiment(
        random_state=args.random_state,
        niterations=args.niterations,
        augmentation=args.augmentation
    )

    print("\n[E4 PySR] 实验完成！")

    # 保存结果（根据augmentation选择不同文件名）
    suffix = '_augmented' if args.augmentation else ''
    output_path = f'outputs/E4_pysr_regression_results{suffix}.json'
    import json
    import numpy as np

    # 转换numpy类型为Python原生类型
    def convert_numpy_types(obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        elif isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        elif isinstance(obj, (np.bool_, np.bool_)):
            return bool(obj)
        elif isinstance(obj, dict):
            return {key: convert_numpy_types(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        return obj

    results_converted = convert_numpy_types(results)

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results_converted, f, indent=2, ensure_ascii=False)
    print(f"结果已保存到: {output_path}")


if __name__ == "__main__":
    main()
