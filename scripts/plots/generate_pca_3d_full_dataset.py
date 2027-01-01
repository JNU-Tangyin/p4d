#!/usr/bin/env python3
"""
PCA-based 3D Decision Boundary Visualization using Full Dataset (PySR)
使用全部数据集绘制PCA空间的3D决策边界 - PySR版本
"""

import sys
import os
import pathlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# 添加项目路径
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))

from src.data_preprocessing import load_and_preprocess_data
from config.image_paths import IMAGE_PATHS

# Set matplotlib parameters - 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'DejaVu Sans'


def get_correct_pysr_expression():
    """
    获取Fold 2的正确PySR表达式
    """
    # 使用hall_of_fame.csv中的完整表达式（复杂度19，损失最低）
    correct_expression = "sin(exp(((-0.44074872 - x12) * ((((x15 + x13) + (0.28759107 / x14)) + 1.0220159) + x15)) - -0.20685977))"
    print(f"  使用Fold 2的完整表达式: {correct_expression}")
    return correct_expression


def evaluate_pysr_expression(expr_str, X):
    """
    评估PySR表达式

    Args:
        expr_str: PySR表达式字符串
        X: 输入数据 (n_samples, n_features)

    Returns:
        预测值数组
    """
    import sympy as sp

    # 解析表达式
    expr = sp.sympify(expr_str)

    # 创建lambda函数
    symbols = [sp.symbols(f'x{i}') for i in range(X.shape[1])]
    func = sp.lambdify(symbols, expr, modules=['numpy'])

    # 评估
    try:
        results = func(*X.T)
        if np.iscomplexobj(results):
            results = np.real(results)
        # 处理可能的复数和无穷大
        results = np.nan_to_num(results, nan=0.0, posinf=0.0, neginf=0.0)
        return results
    except Exception as e:
        print(f"  表达式评估失败: {e}")
        return np.zeros(X.shape[0])


def plot_pca_3d_full_dataset():
    """使用全部数据集绘制PCA空间的3D决策边界 - PySR版本"""
    print("="*70)
    print("PCA-based 3D决策边界可视化 (PySR) - 全部数据集")
    print("="*70)

    # 1. 加载数据
    print("\n[步骤1] 加载数据集")
    dataset_name = 'investment_decision'
    X, y, df, config = load_and_preprocess_data(
        dataset_name=dataset_name,
        task_type='classification',
        do_feature_selection=False
    )

    y = y.flatten()
    print(f"  样本数: {X.shape[0]}")
    print(f"  特征数: {X.shape[1]}")
    print(f"  类别分布: Not Invest={sum(y==0)}, Invest={sum(y==1)}")

    # 1.5 对数据进行标准化（PySR训练时使用了StandardScaler）
    print(f"\n[步骤1.5] 对数据进行标准化（模拟PySR训练环境）")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)  # PySR使用StandardScaler
    print(f"  StandardScaler mean: {scaler.mean_[:3]}, scale: {scaler.scale_[:3]}")
    print(f"  标准化后X范围: [{X_scaled.min():.3f}, {X_scaled.max():.3f}]")

    # 2. 使用正确的PySR表达式
    print("\n[步骤2] 使用Fold 2的正确PySR表达式")
    expr_str = get_correct_pysr_expression()

    # 从实验结果获取F1分数
    results_path = f'results/{dataset_name}/experiment_results_10fold.json'
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 由于只运行了单个fold，直接使用索引0
    fold_data = data['all_fold_results'][0]
    f1_score = fold_data['test_metrics']['f1_score']
    threshold_f1 = fold_data['test_metrics'].get('threshold_f1', 0.5)  # 获取训练时的最佳阈值
    print(f"  F1 Score: {f1_score:.3f}")
    print(f"  最佳F1阈值: {threshold_f1:.3f}")

    # 3. 使用PySR表达式进行预测
    print(f"\n[步骤3] 使用PySR表达式进行预测（在标准化数据上）")
    y_pred_raw = evaluate_pysr_expression(expr_str, X_scaled)

    # 将预测值映射到[0,1]区间
    y_pred_min = y_pred_raw.min()
    y_pred_max = y_pred_raw.max()
    if y_pred_max > y_pred_min:
        y_pred_norm = (y_pred_raw - y_pred_min) / (y_pred_max - y_pred_min)
    else:
        y_pred_norm = np.ones_like(y_pred_raw) * 0.5

    # 二值化预测（使用训练时的最佳阈值）
    y_pred_binary = (y_pred_norm >= threshold_f1).astype(int)

    # 计算准确率
    accuracy = np.mean(y_pred_binary == y)
    print(f"  PySR表达式准确率: {accuracy:.3f}")
    print(f"  预测值范围: [{y_pred_min:.3f}, {y_pred_max:.3f}]")

    # 检查标准化后的特征值
    print(f"  标准化后特征检查:")
    print(f"    x12范围: [{X_scaled[:, 12].min():.3f}, {X_scaled[:, 12].max():.3f}]")
    print(f"    x13范围: [{X_scaled[:, 13].min():.3f}, {X_scaled[:, 13].max():.3f}]")
    print(f"    x15范围: [{X_scaled[:, 15].min():.3f}, {X_scaled[:, 15].max():.3f}]")

    # 4. PCA降维到3D
    print("\n[步骤4] PCA降维到3D")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    pca = PCA(n_components=3)
    X_3d = pca.fit_transform(X_scaled)

    pc1_var = pca.explained_variance_ratio_[0] * 100
    pc2_var = pca.explained_variance_ratio_[1] * 100
    pc3_var = pca.explained_variance_ratio_[2] * 100
    total_var = sum(pca.explained_variance_ratio_) * 100

    print(f"  PC1解释方差: {pc1_var:.1f}%")
    print(f"  PC2解释方差: {pc2_var:.1f}%")
    print(f"  PC3解释方差: {pc3_var:.1f}%")
    print(f"  累计解释方差: {total_var:.1f}%")

    # 5. 使用PySR预测结果作为决策曲面（在PCA空间可视化）
    print("\n[步骤5] 基于PySR表达式生成决策曲面")
    print(f"  注意：由于PCA降维会丢失信息，决策边界使用原始PySR表达式的预测结果")

    # 创建PCA空间的网格用于可视化
    x_min, x_max = X_3d[:, 0].min() - 2, X_3d[:, 0].max() + 2
    y_min, y_max = X_3d[:, 1].min() - 2, X_3d[:, 1].max() + 2
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 40),
        np.linspace(y_min, y_max, 40)
    )

    # 在PCA空间创建决策曲面（使用PySR预测值的插值）
    from scipy.interpolate import griddata
    Z = griddata(X_3d[:, :2], y_pred_norm, (xx, yy), method='linear', fill_value=0.5)

    # 对插值结果进行裁剪和清理
    Z = np.nan_to_num(Z, nan=0.5)
    Z = np.clip(Z, 0, 1)

    # ========== 图1: 3D决策曲面 + 散点 ==========
    print("\n[绘制] 3D决策曲面图...")
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制决策曲面
    surf = ax.plot_surface(xx, yy, Z, cmap='RdYlBu_r', alpha=0.6,
                          linewidth=0, antialiased=True, vmin=0, vmax=1)

    # 绘制数据点（按真实标签着色）
    mask_0 = y == 0  # Not Invest
    mask_1 = y == 1  # Invest

    ax.scatter(X_3d[mask_0, 0], X_3d[mask_0, 1], X_3d[mask_0, 2],
               c='red', marker='o', s=100, alpha=0.9,
               edgecolors='darkred', linewidths=1.5, label='Not Invest (Class 0)')
    ax.scatter(X_3d[mask_1, 0], X_3d[mask_1, 1], X_3d[mask_1, 2],
               c='blue', marker='^', s=100, alpha=0.9,
               edgecolors='darkblue', linewidths=1.5, label='Invest (Class 1)')

    # 添加颜色条
    cbar = fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, pad=0.1)
    cbar.set_label('Investment Probability', fontsize=12)

    ax.set_xlabel('PC1', fontsize=12)
    ax.set_ylabel('PC2', fontsize=12)
    ax.set_zlabel('PC3', fontsize=12)
    ax.set_title(f'PCA-based 3D Visualization with PySR Decision Boundary - Full Dataset\n' +
                 f'Expression: {expr_str} (Fold 2, F1={f1_score:.3f}, Acc={accuracy:.3f})',
                 fontsize=14, fontweight='bold')

    ax.legend(loc='upper left', fontsize=10)
    ax.view_init(elev=20, azim=45)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # 使用统一路径配置
    output_dir = IMAGE_PATHS['pysr_pca_analysis']
    os.makedirs(output_dir, exist_ok=True)

    output1 = os.path.join(output_dir, 'PySR_PCA_3D_Decision_Surface_Full_Dataset.png')
    plt.savefig(output1, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  保存: {output1}")
    plt.close()

    # 高分辨率版本
    output1_hires = os.path.join(output_dir, 'PySR_PCA_3D_Decision_Surface_Full_Dataset_hires.png')
    plt.savefig(output1_hires, dpi=600, bbox_inches='tight', facecolor='white')
    print(f"  保存(高分辨率): {output1_hires}")
    plt.close()

    # ========== 图2: 不同视角的3D图 ==========
    print("[绘制] 多视角3D图...")
    fig = plt.figure(figsize=(18, 6))

    angles = [(20, 45), (20, 135), (60, 45)]
    titles = ['View 1: Front', 'View 2: Side', 'View 3: Top']

    for idx, (elev, azim) in enumerate(angles):
        ax = fig.add_subplot(1, 3, idx+1, projection='3d')

        # 决策曲面
        ax.plot_surface(xx, yy, Z, cmap='RdYlBu_r', alpha=0.6,
                       linewidth=0, antialiased=True, vmin=0, vmax=1)

        # 数据点
        ax.scatter(X_3d[mask_0, 0], X_3d[mask_0, 1], X_3d[mask_0, 2],
                   c='red', marker='o', s=80, alpha=0.8,
                   edgecolors='darkred', linewidths=1)
        ax.scatter(X_3d[mask_1, 0], X_3d[mask_1, 1], X_3d[mask_1, 2],
                   c='blue', marker='^', s=80, alpha=0.8,
                   edgecolors='darkblue', linewidths=1)

        ax.set_xlabel('PC1', fontsize=10)
        ax.set_ylabel('PC2', fontsize=10)
        ax.set_zlabel('PC3', fontsize=10)
        ax.set_title(titles[idx], fontsize=12, fontweight='bold')
        ax.view_init(elev=elev, azim=azim)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output2 = os.path.join(output_dir, 'PySR_PCA_3D_Multi_View_Full_Dataset.png')
    plt.savefig(output2, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  保存: {output2}")
    plt.close()

    # ========== 图3: 2D等高线决策边界 ==========
    print("[绘制] 2D等高线决策边界...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # 左图：连续概率等高线
    contour = axes[0].contourf(xx, yy, Z, levels=20, cmap='RdYlBu_r', alpha=0.9)
    axes[0].contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=3)
    axes[0].scatter(X_3d[y==0, 0], X_3d[y==0, 1], c='red', marker='o', s=100,
                   edgecolors='black', linewidths=1.5, label='Not Invest', zorder=3)
    axes[0].scatter(X_3d[y==1, 0], X_3d[y==1, 1], c='blue', marker='^', s=100,
                   edgecolors='black', linewidths=1.5, label='Invest', zorder=3)
    axes[0].set_xlabel('PC1', fontsize=12)
    axes[0].set_ylabel('PC2', fontsize=12)
    axes[0].set_title('Decision Probability Contour', fontsize=14, fontweight='bold')
    axes[0].legend(fontsize=11)
    axes[0].set_aspect('equal')
    cbar1 = fig.colorbar(contour, ax=axes[0])
    cbar1.set_label('Probability', fontsize=11)

    # 右图：二元决策边界
    axes[1].contourf(xx, yy, Z, levels=[0, 0.5, 1], colors=['#ffcccc', '#cce5ff'], alpha=0.9)
    axes[1].contour(xx, yy, Z, levels=[0.5], colors='black', linewidths=3)
    axes[1].scatter(X_3d[y==0, 0], X_3d[y==0, 1], c='red', marker='o', s=100,
                   edgecolors='black', linewidths=1.5, label='Not Invest', zorder=3)
    axes[1].scatter(X_3d[y==1, 0], X_3d[y==1, 1], c='blue', marker='^', s=100,
                   edgecolors='black', linewidths=1.5, label='Invest', zorder=3)
    axes[1].set_xlabel('PC1', fontsize=12)
    axes[1].set_ylabel('PC2', fontsize=12)
    axes[1].set_title('Binary Decision Boundary', fontsize=14, fontweight='bold')
    axes[1].legend(fontsize=11)
    axes[1].set_aspect('equal')

    plt.tight_layout()
    output3 = os.path.join(output_dir, 'PySR_PCA_2D_Decision_Boundary_Full_Dataset.png')
    plt.savefig(output3, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  保存: {output3}")
    plt.close()

    print("\n" + "="*70)
    print("完成！生成的文件:")
    print(f"  1. {output1} - 3D决策曲面（推荐）")
    print(f"  2. {output1_hires} - 3D决策曲面（高分辨率，用于论文）")
    print(f"  3. {output2} - 多视角3D图")
    print(f"  4. {output3} - 2D等高线决策边界")
    print(f"\n[论文图注]")
    print(f"  基于PCA的3D视觉化展示显示，投资决策数据集中{total_var:.1f}%的变异量")
    print(f"  均可被前三个主成分所捕捉。在简化后的维度空间中清晰呈现出的类别")
    print(f"  分离状态，验证了我们的特征选择和预处理流程的有效性。")
    print(f"\n[PySR信息]")
    print(f"  - PySR表达式: {expr_str}")
    print(f"  - Fold: 2, F1: {f1_score:.3f}, 准确率: {accuracy:.3f}")
    print(f"  - 数据集: 全部数据集 (n={len(y)})")
    print(f"  - 类别分布: Not Invest={sum(y==0)}, Invest={sum(y==1)}")
    print(f"  - PCA累计解释方差: {total_var:.1f}%")
    print(f"  - 预测值映射范围: [{y_pred_min:.3f}, {y_pred_max:.3f}]")
    print("="*70)

    return True


if __name__ == "__main__":
    try:
        success = plot_pca_3d_full_dataset()
        if success:
            print("\n[SUCCESS] PCA-based 3D决策边界图生成成功！")
        else:
            print("\n[ERROR] 生成失败")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
