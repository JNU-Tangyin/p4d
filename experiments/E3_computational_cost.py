"""
E3: 计算成本测量
测量PhySO、PySR、gplearn在分类和回归任务上的训练和推理时间
"""

import os
import sys
import numpy as np
import pandas as pd
import platform

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from experiments.common import Timer
from experiments.E1_sr_comparison import SRMethodAdapter
from experiments.common import load_dataset, load_cv_splits, process_fold


def measure_training_cost(X_train, y_train, method='physo', seed=42, epochs=15, task_type='classification'):
    """
    测量训练时间

    Args:
        X_train: 训练数据
        y_train: 训练标签
        method: SR方法 ('physo', 'pysr', 'gplearn')
        seed: 随机种子
        epochs: 训练轮数
        task_type: 任务类型

    Returns:
        training_time: 训练时间（秒）
    """
    timer = Timer()
    timer.start()

    model = SRMethodAdapter(method=method, seed=seed, epochs=epochs)

    # PhySO需要转置为 (features x samples)
    if method == 'physo':
        X_train = X_train.T
        X_names = [f'X{i}' for i in range(X_train.shape[0])]
    else:
        X_names = [f'X{i}' for i in range(X_train.shape[1])]

    model.fit(X_train, y_train, X_names=X_names)

    training_time = timer.stop()
    return training_time


def run_computational_cost_analysis():
    """
    运行计算成本分析

    Returns:
        cost_df: 计算成本结果DataFrame
    """
    print(f"\n{'='*70}")
    print("E3: Computational Cost Analysis")
    print(f"{'='*70}\n")

    # 系统信息
    try:
        import psutil
        hardware_info = {
            'cpu': platform.processor(),
            'cores': str(os.cpu_count()),
            'ram': f"{psutil.virtual_memory().total / 1024**3:.2f} GB"
        }
    except ImportError:
        hardware_info = {
            'cpu': platform.processor(),
            'cores': str(os.cpu_count()),
            'ram': 'Unknown'
        }
    print(f"Hardware: {hardware_info['cpu']}, {hardware_info['cores']} cores, {hardware_info['ram']} RAM")

    # 测试的方法列表（暂时跳过PhySO，因为它有数据格式问题）
    methods = ['pysr', 'gplearn']  # 优先测试PySR
    epochs_test = 5  # 使用较少epoch以加快测试

    results = []

    # === 分类任务 ===
    print("\n" + "="*70)
    print("分类任务 - 训练和推理时间测量")
    print("="*70)

    # 加载数据
    X, y, config = load_dataset('investment_decision', task_type='classification')
    cv_splits = load_cv_splits('outputs/cv_splits_seed42.json')

    # 使用第一个fold
    fold_idx = 0
    train_idx = cv_splits[f'fold_{fold_idx}']['train']
    test_idx = cv_splits[f'fold_{fold_idx}']['test']

    X_train_fold = X[train_idx]
    y_train_fold = y[train_idx]
    X_test_fold = X[test_idx]
    y_test_fold = y[test_idx]

    # 预处理
    X_train_processed, X_test_processed, _ = process_fold(
        X_train_fold, y_train_fold, X_test_fold,
        task_type='classification',
        feature_threshold=0.1,
        do_standardize=True
    )

    for method in methods:
        print(f"\n--- {method.upper()} ---")

        # 测量训练时间
        try:
            training_time = measure_training_cost(
                X_train_processed.copy(), y_train_fold,
                method=method, seed=42, epochs=epochs_test, task_type='classification'
            )
            print(f"  训练时间 ({epochs_test} epochs, 单fold): {training_time:.2f} 秒")

            # 估算完整训练时间（15 epochs × 10 folds）
            if method == 'pysr':
                # PySR使用iterations而非epochs，100 iterations约等于15 epochs的效果
                estimated_full_time = training_time * (100 / 100) * 10  # PySR: niterations=100
            elif method == 'gplearn':
                # gplearn使用generations
                estimated_full_time = training_time * (50 / 50) * 10  # gplearn: generations=50
            else:  # physo
                estimated_full_time = training_time * (15 / epochs_test) * 10

            print(f"  估算完整训练时间 (完整配置 × 10 folds): {estimated_full_time / 60:.2f} 分钟")

            # 测量推理时间（需要重新训练模型）
            model = SRMethodAdapter(method=method, seed=42, epochs=epochs_test)

            if method == 'physo':
                X_train_temp = X_train_processed.copy().T
                X_names = [f'X{i}' for i in range(X_train_temp.shape[0])]
                X_test_temp = X_test_processed.copy().T
            else:
                X_train_temp = X_train_processed.copy()
                X_names = [f'X{i}' for i in range(X_train_temp.shape[1])]
                X_test_temp = X_test_processed.copy()

            model.fit(X_train_temp, y_train_fold, X_names=X_names)

            # 手动测量推理时间（避免依赖measure_inference_time）
            import time
            times = []
            for _ in range(1000):
                start = time.perf_counter()
                if method == 'physo':
                    _ = model.predict(X_test_temp)
                else:
                    _ = model.predict_proba(X_test_temp)
                end = time.perf_counter()
                times.append((end - start) / len(X_test_temp))

            avg_time = np.mean(times)
            std_time = np.std(times)
            print(f"  单样本推理时间: {avg_time * 1000:.4f} ± {std_time * 1000:.4f} 毫秒")

            # 记录结果
            results.append({
                'task': 'classification',
                'method': method.upper(),
                'phase': 'single_fold_training',
                'time_seconds': training_time,
                'hardware': f"{hardware_info['cpu']}_{hardware_info['cores']}cores",
                'notes': f'{epochs_test} epochs, single fold'
            })

            results.append({
                'task': 'classification',
                'method': method.upper(),
                'phase': 'estimated_full_training',
                'time_seconds': estimated_full_time,
                'hardware': f"{hardware_info['cpu']}_{hardware_info['cores']}cores",
                'notes': 'full config × 10 folds (estimated)'
            })

            results.append({
                'task': 'classification',
                'method': method.upper(),
                'phase': 'inference_per_sample',
                'time_seconds': avg_time,
                'hardware': f"{hardware_info['cpu']}_{hardware_info['cores']}cores",
                'notes': f'mean of 1000 iterations'
            })

        except Exception as e:
            print(f"  [ERROR] {method} 失败: {e}")
            continue

    # === 回归任务 ===
    print("\n" + "="*70)
    print("回归任务 - 训练和推理时间测量")
    print("="*70)

    # 加载回归数据
    X_reg, y_reg, config_reg = load_dataset(
        'investment_decision',
        target_column='预期利润额（万元）',
        task_type='regression'
    )

    # 简单split（80%训练，20%测试）
    from sklearn.model_selection import train_test_split
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=0.2, random_state=42
    )

    # 标准化（使用StandardScaler，与E4一致）
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_train_reg_scaled = scaler.fit_transform(X_train_reg)
    X_test_reg_scaled = scaler.transform(X_test_reg)

    # 只测试PySR（因为E4中PySR表现最好）
    print(f"\n--- PySR (回归) ---")

    try:
        # 测量训练时间
        training_time_reg = measure_training_cost(
            X_train_reg_scaled, y_train_reg,
            method='pysr', seed=42, epochs=15, task_type='regression'
        )
        print(f"  回归训练时间: {training_time_reg:.2f} 秒")

        # 测量推理时间
        model_reg = SRMethodAdapter(method='pysr', seed=42, epochs=15)
        X_names_reg = [f'X{i}' for i in range(X_train_reg_scaled.shape[1])]
        model_reg.fit(X_train_reg_scaled, y_train_reg, X_names=X_names_reg)

        # 测量推理时间（PySR回归任务需要预测连续值）
        # 直接使用PySR的predict方法（不通过SRMethodAdapter）
        import time
        times = []
        for _ in range(1000):
            start = time.perf_counter()
            _ = model_reg.model.predict(X_test_reg_scaled)
            end = time.perf_counter()
            times.append((end - start) / len(X_test_reg_scaled))

        avg_time_reg = np.mean(times)
        std_time_reg = np.std(times)
        print(f"  单样本推理时间: {avg_time_reg * 1000:.4f} ± {std_time_reg * 1000:.4f} 毫秒")

        results.append({
            'task': 'regression',
            'method': 'PYSR',
            'phase': 'training',
            'time_seconds': training_time_reg,
            'hardware': f"{hardware_info['cpu']}_{hardware_info['cores']}cores",
            'notes': 'StandardScaler'
        })

        results.append({
            'task': 'regression',
            'method': 'PYSR',
            'phase': 'inference_per_sample',
            'time_seconds': avg_time_reg,
            'hardware': f"{hardware_info['cpu']}_{hardware_info['cores']}cores",
            'notes': 'mean of 1000 iterations'
        })

    except Exception as e:
        print(f"  [ERROR] PySR回归失败: {e}")
        import traceback
        traceback.print_exc()

    # 保存和打印结果
    cost_df = pd.DataFrame(results)

    print("\n" + "="*70)
    print("计算成本汇总")
    print("="*70)
    print(cost_df.to_string(index=False))
    print("="*70)

    # 保存结果
    output_path = 'outputs/computational_cost.csv'
    cost_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[E3] 计算成本结果已保存: {output_path}")

    return cost_df


def main():
    """主函数"""
    cost_df = run_computational_cost_analysis()
    print("\n[E3] 计算成本分析完成！")


if __name__ == "__main__":
    main()
