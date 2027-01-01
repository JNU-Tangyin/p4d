"""
E4: 回归Ablation实验（PySR版本）
对比SR_raw、OLS、Lasso在回归任务上的性能
使用PySR符号回归方法

支持两种模式:
1. 单次split模式 (默认): 使用单次train/test split
2. CV模式: 使用10-fold GroupKFold交叉验证
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import GroupKFold

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from src.data_preprocessing import load_and_preprocess_data, split_data
from src.evaluation import get_regression_metrics
from experiments.E1_sr_comparison import SRMethodAdapter


def run_regression_ablation(random_state=42, augmentation=False):
    """
    运行回归Ablation实验

    Args:
        random_state: 随机种子
        augmentation: 是否启用数据增强（默认False）

    Returns:
        results_df: 对比结果DataFrame
    """
    print(f"\n{'='*70}")
    print("E4: Regression Ablation (PySR) - SR vs OLS vs Lasso")
    print(f"{'='*70}")
    print(f"Random Seed: {random_state}")
    print(f"Data Augmentation: {augmentation}")
    print(f"{'='*70}\n")

    # 1. 加载数据（回归任务）- 避免数据泄漏，不进行全局标准化
    print("[步骤1] 加载回归数据集（无全局标准化，避免数据泄漏）...")
    dataset_name = 'investment_decision'
    target_column = '预期利润额（万元）'
    task_type = 'regression'

    X, y, _, _ = load_and_preprocess_data(
        dataset_name=dataset_name,
        target_column=target_column,
        task_type=task_type,
        apply_scaling=False,  # 关键：不进行全局标准化，避免数据泄漏
        augmentation=augmentation  # 支持数据增强（与E1/E2一致）
    )
    print(f"数据加载完成: X={X.shape}, y={y.shape}")
    print(f"原始X范围: {X.min():.2f} - {X.max():.2f}")
    print(f"目标y范围: {y.min():.2f} - {y.max():.2f}")

    # 2. 数据分割（先分割，避免数据泄漏）
    print("\n[步骤2] 数据分割...")
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=0.2, random_state=random_state
    )
    print(f"训练集: X={X_train.shape}, y={y_train.shape}")
    print(f"测试集: X={X_test.shape}, y={y_test.shape}")

    # 3. 标准化（在训练集上fit，应用到测试集 - 避免数据泄漏）
    print("\n[步骤3] 在训练集上fit标准化器，应用到测试集...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # 在训练集上fit
    X_test_scaled = scaler.transform(X_test)        # 用训练参数transform测试集
    print("标准化完成（无数据泄漏）")

    # 4. PySR训练（使用标准化数据）
    print("\n[步骤4] 训练PySR模型...")

    # 使用SRMethodAdapter，method='pysr'
    # 注意：SRMethodAdapter需要 (features x samples) 格式
    sr_model = SRMethodAdapter(method='pysr', seed=random_state, epochs=100)

    # 转置数据为PySR需要的格式
    X_train_transposed = X_train_scaled.T
    X_test_transposed = X_test_scaled.T

    print(f"  训练PySR模型（niterations=100）...")

    # 训练模型
    sr_model.fit(
        X_train_transposed, y_train,
        X_names=[f'x{i}' for i in range(X_train_transposed.shape[0])],
        y_name="y"
    )

    print(f"  PySR训练完成")

    # 获取最佳表达式
    best_expr = sr_model.get_expression()
    print(f"  学习到的表达式: {best_expr}")

    # 预测（PySR的predict需要 (samples x features) 格式）
    y_train_sr_raw = sr_model.model.predict(X_train_scaled)
    y_test_sr_raw = sr_model.model.predict(X_test_scaled)

    # 处理NaN/Inf
    y_train_sr_raw = np.nan_to_num(y_train_sr_raw, nan=0.0, posinf=1e6, neginf=-1e6)
    y_test_sr_raw = np.nan_to_num(y_test_sr_raw, nan=0.0, posinf=1e6, neginf=-1e6)

    # 5. OLS回归
    print("\n[步骤5] 训练OLS回归...")
    ols = LinearRegression()
    ols.fit(X_train_scaled, y_train)
    y_test_ols = ols.predict(X_test_scaled)
    print("OLS训练完成")

    # 6. Lasso回归
    print("\n[步骤6] 训练Lasso回归...")
    lasso = LassoCV(cv=5, random_state=0)
    lasso.fit(X_train_scaled, y_train)
    y_test_lasso = lasso.predict(X_test_scaled)
    print(f"Lasso训练完成 (alpha={lasso.alpha_:.4f})")

    # 7. 评估和对比
    print("\n[步骤7] 评估模型性能...")

    results = []

    # SR_raw
    metrics_sr_raw = get_regression_metrics(y_test, y_test_sr_raw)
    results.append({
        'model': 'SR_raw',
        'r2': metrics_sr_raw['R-squared'],
        'rmse': metrics_sr_raw['RMSE'],
        'mae': metrics_sr_raw['MAE'],
        'correlation': metrics_sr_raw.get('correlation', 0.0),
        'notes': '无校准'
    })

    # OLS
    metrics_ols = get_regression_metrics(y_test, y_test_ols)
    results.append({
        'model': 'OLS',
        'r2': metrics_ols['R-squared'],
        'rmse': metrics_ols['RMSE'],
        'mae': metrics_ols['MAE'],
        'correlation': metrics_ols.get('correlation', 0.0),
        'notes': 'StandardScaler'
    })

    # Lasso
    metrics_lasso = get_regression_metrics(y_test, y_test_lasso)
    results.append({
        'model': 'Lasso',
        'r2': metrics_lasso['R-squared'],
        'rmse': metrics_lasso['RMSE'],
        'mae': metrics_lasso['MAE'],
        'correlation': metrics_lasso.get('correlation', 0.0),
        'notes': f'LassoCV(cv=5, alpha={lasso.alpha_:.4f})'
    })

    # 8. 输出结果
    results_df = pd.DataFrame(results)

    # 打印结果
    print("\n" + "="*70)
    print("回归Ablation结果对比")
    print("="*70)
    print(results_df.to_string(index=False))
    print("="*70)

    # 保存结果（根据augmentation选择不同文件名，与E1/E2保持一致）
    suffix = '_augmented' if augmentation else ''
    output_path = f'outputs/regression_ablation{suffix}.csv'
    results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[E4] 结果已保存: {output_path}")

    # 9. 验证检查
    print("\n[验证检查]")
    sr_raw_r2 = results_df[results_df['model'] == 'SR_raw']['r2'].values[0]
    ols_r2 = results_df[results_df['model'] == 'OLS']['r2'].values[0]

    if sr_raw_r2 > ols_r2:
        print(f"  ✓ SR_raw (R²={sr_raw_r2:.3f}) > OLS (R²={ols_r2:.3f})")
    else:
        print(f"  ✗ SR_raw (R²={sr_raw_r2:.3f}) < OLS (R²={ols_r2:.3f})")

    return results_df


def run_regression_ablation_cv(random_state=42, augmentation=False, n_folds=10):
    """
    运行回归Ablation实验 - 10-fold GroupKFold CV模式
    对比SR、OLS、Lasso在回归任务上的性能

    Args:
        random_state: 随机种子
        augmentation: 是否启用数据增强（默认False）
        n_folds: fold数量（默认10）

    Returns:
        cv_summary: 包含所有模型CV结果的字典
    """
    print(f"\n{'='*70}")
    print("E4: Regression Ablation CV (PySR) - SR vs OLS vs Lasso")
    print(f"{'='*70}")
    print(f"Random Seed: {random_state}")
    print(f"Data Augmentation: {augmentation}")
    print(f"CV Method: {n_folds}-fold GroupKFold")
    print(f"{'='*70}\n")

    # 1. 加载数据（回归任务）- 不进行全局标准化
    print("[步骤1] 加载回归数据集（无全局标准化）...")
    dataset_name = 'investment_decision'
    target_column = '预期利润额（万元）'
    task_type = 'regression'

    X, y, _, groups = load_and_preprocess_data(
        dataset_name=dataset_name,
        target_column=target_column,
        task_type=task_type,
        apply_scaling=False,  # 关键：不进行全局标准化
        augmentation=augmentation,
        return_groups=True  # 返回group标签用于GroupKFold
    )
    print(f"数据加载完成: X={X.shape}, y={y.shape}")

    # 数据增强验证
    n_unique_groups = len(np.unique(groups))
    samples_per_group = len(X) // n_unique_groups
    print(f"原始项目数: {n_unique_groups}")
    print(f"总样本数: {len(X)} (每个项目平均{samples_per_group}样本)")

    # 2. 设置GroupKFold
    print(f"\n[步骤2] 设置{n_folds}-fold GroupKFold...")
    gkf = GroupKFold(n_splits=n_folds)

    # 3. 运行交叉验证
    print(f"\n[步骤3] 运行{n_folds}-fold交叉验证...")

    # 存储每个模型在各fold的结果
    fold_results = {
        'PySR': {'r2': [], 'rmse': [], 'mae': []},
        'OLS': {'r2': [], 'rmse': [], 'mae': []},
        'Lasso': {'r2': [], 'rmse': [], 'mae': []}
    }

    for fold_idx, (train_idx, test_idx) in enumerate(gkf.split(X, y, groups)):
        fold_id = fold_idx + 1
        print(f"\n--- Fold {fold_id}/{n_folds} ---")

        # 3.1 数据分割
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        print(f"  训练集: {len(y_train)} 样本, 测试集: {len(y_test)} 样本")

        # 3.2 特征选择（在训练集上进行）
        # 计算训练集特征与目标变量的相关性
        df_temp = pd.DataFrame(X_train)
        correlations = abs(df_temp.corrwith(pd.Series(y_train)))
        selected_features = correlations >= 0.1

        if selected_features.sum() == 0:
            selected_indices = list(range(X_train.shape[1]))
        else:
            selected_indices = [i for i, selected in enumerate(selected_features) if selected]

        X_train_selected = X_train[:, selected_indices]
        X_test_selected = X_test[:, selected_indices]
        print(f"  特征选择: {X_train.shape[1]} -> {len(selected_indices)} 特征")

        # 3.3 标准化（在训练集上fit）
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_selected)
        X_test_scaled = scaler.transform(X_test_selected)

        # 3.4 训练PySR
        print(f"  训练PySR...")
        sr_model = SRMethodAdapter(method='pysr', seed=random_state + fold_id, epochs=100)
        X_train_transposed = X_train_scaled.T

        sr_model.fit(
            X_train_transposed, y_train,
            X_names=[f'x{i}' for i in range(X_train_transposed.shape[0])],
            y_name="y"
        )

        y_test_sr = sr_model.model.predict(X_test_scaled)
        y_test_sr = np.nan_to_num(y_test_sr, nan=0.0, posinf=1e6, neginf=-1e6)

        metrics_sr = get_regression_metrics(y_test, y_test_sr)
        fold_results['PySR']['r2'].append(metrics_sr['R-squared'])
        fold_results['PySR']['rmse'].append(metrics_sr['RMSE'])
        fold_results['PySR']['mae'].append(metrics_sr['MAE'])
        print(f"  PySR R²: {metrics_sr['R-squared']:.4f}")

        # 3.5 训练OLS
        print(f"  训练OLS...")
        ols = LinearRegression()
        ols.fit(X_train_scaled, y_train)
        y_test_ols = ols.predict(X_test_scaled)

        metrics_ols = get_regression_metrics(y_test, y_test_ols)
        fold_results['OLS']['r2'].append(metrics_ols['R-squared'])
        fold_results['OLS']['rmse'].append(metrics_ols['RMSE'])
        fold_results['OLS']['mae'].append(metrics_ols['MAE'])
        print(f"  OLS R²: {metrics_ols['R-squared']:.4f}")

        # 3.6 训练Lasso
        print(f"  训练Lasso...")
        lasso = LassoCV(cv=5, random_state=0)
        lasso.fit(X_train_scaled, y_train)
        y_test_lasso = lasso.predict(X_test_scaled)

        metrics_lasso = get_regression_metrics(y_test, y_test_lasso)
        fold_results['Lasso']['r2'].append(metrics_lasso['R-squared'])
        fold_results['Lasso']['rmse'].append(metrics_lasso['RMSE'])
        fold_results['Lasso']['mae'].append(metrics_lasso['MAE'])
        print(f"  Lasso R²: {metrics_lasso['R-squared']:.4f}")

    # 4. 计算汇总统计
    print(f"\n{'='*70}")
    print("交叉验证结果汇总 (Mean ± Std)")
    print(f"{'='*70}")

    cv_summary = {}
    for model_name in ['PySR', 'OLS', 'Lasso']:
        r2_mean = np.mean(fold_results[model_name]['r2'])
        r2_std = np.std(fold_results[model_name]['r2'])
        rmse_mean = np.mean(fold_results[model_name]['rmse'])
        rmse_std = np.std(fold_results[model_name]['rmse'])
        mae_mean = np.mean(fold_results[model_name]['mae'])
        mae_std = np.std(fold_results[model_name]['mae'])

        cv_summary[model_name] = {
            'r2_mean': r2_mean,
            'r2_std': r2_std,
            'rmse_mean': rmse_mean,
            'rmse_std': rmse_std,
            'mae_mean': mae_mean,
            'mae_std': mae_std
        }

        print(f"\n{model_name}:")
        print(f"  R²: {r2_mean:.4f} ± {r2_std:.4f}")
        print(f"  RMSE: {rmse_mean:.2f} ± {rmse_std:.2f}")
        print(f"  MAE: {mae_mean:.2f} ± {mae_std:.2f}")

    print(f"\n{'='*70}")

    # 5. 保存结果
    suffix = '_augmented' if augmentation else ''
    output_path = f'outputs/regression_ablation_cv{suffix}.csv'

    # 创建DataFrame保存
    save_data = []
    for model_name in ['PySR', 'OLS', 'Lasso']:
        save_data.append({
            'model': model_name,
            'r2': f"{cv_summary[model_name]['r2_mean']:.4f} ± {cv_summary[model_name]['r2_std']:.4f}",
            'rmse': f"{cv_summary[model_name]['rmse_mean']:.2f} ± {cv_summary[model_name]['rmse_std']:.2f}",
            'mae': f"{cv_summary[model_name]['mae_mean']:.2f} ± {cv_summary[model_name]['mae_std']:.2f}"
        })

    results_df = pd.DataFrame(save_data)
    results_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[E4_CV] 结果已保存: {output_path}")

    return cv_summary


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='E4: Regression Ablation (PySR)')
    parser.add_argument('--random_state', type=int, default=42, help='Random seed')
    parser.add_argument('--augmentation', action='store_true',
                       help='Enable data augmentation (Gaussian Copula)')
    parser.add_argument('--cv', action='store_true',
                       help='Use 10-fold GroupKFold CV instead of single split')

    args = parser.parse_args()

    if args.cv:
        # CV模式
        results = run_regression_ablation_cv(
            random_state=args.random_state,
            augmentation=args.augmentation
        )
    else:
        # 单次split模式（原有功能）
        results = run_regression_ablation(
            random_state=args.random_state,
            augmentation=args.augmentation
        )

    print("\n[E4] 回归Ablation实验完成！")


if __name__ == "__main__":
    main()
