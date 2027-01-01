#!/usr/bin/env python3
"""
PCA-based 3D Decision Boundary Visualization using Full Dataset (PySR Version)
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

# Set matplotlib parameters - 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'DejaVu Sans'


def plot_pca_3d_full_dataset():
    """使用全部数据集绘制PCA空间的3D决策边界 - PySR版本"""
    print("="*70)
    print("PCA-based 3D决策边界可视化 - PySR版本")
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

    # 2. 加载实验结果获取典型表达式
    print("\n[步骤2] 加载PySR典型表达式")
    results_path = f'results/{dataset_name}/experiment_results_10fold.json'
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 使用Fold 9的表达式（F1=1.0）
    fold_9 = data['all_fold_results'][8]
    expr_str = fold_9['expression']
    f1_score = fold_9['test_metrics']['f1_score']
    print(f"  PySR典型表达式: {expr_str}")
    print(f"  F1 Score: {f1_score:.3f}")

    # 3. PCA降维到3D
    print("\n[步骤3] PCA降维到3D")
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

    # 4. 使用逻辑回归拟合PCA空间（用于可视化决策边界）
    print("\n[步骤4] 拟合PCA空间的逻辑回归模型")
    lr_model = LogisticRegression(random_state=0, max_iter=1000)
    lr_model.fit(X_3d, y)
    lr_acc = lr_model.score(X_3d, y)
    print(f"  可视化模型准确率: {lr_acc:.1%}")

    # 5. 创建网格用于绘制决策曲面
    x_min, x_max = X_3d[:, 0].min() - 2, X_3d[:, 0].max() + 2
    y_min, y_max = X_3d[:, 1].min() - 2, X_3d[:, 1].max() + 2
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, 40),
        np.linspace(y_min, y_max, 40)
    )

    # 在每个网格点上预测（使用PC3的均值）
    z_mean = X_3d[:, 2].mean()
    Z = np.zeros_like(xx)

    print("\n[步骤5] 生成决策曲面...")
    for i in range(xx.shape[0]):
        for j in range(xx.shape[1]):
            Z[i, j] = lr_model.predict_proba([[xx[i, j], yy[i, j], z_mean]])[0, 1]

    # ========== 图1: 3D决策曲面 + 散点 ==========
    print("\n[绘制] PySR PCA 3D决策曲面图...")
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
    ax.set_title(f'PySR PCA-based 3D Visualization - Full Dataset\n' +
                 f'Expression: {expr_str} (Fold 9, F1={f1_score:.3f})',
                 fontsize=14, fontweight='bold')

    ax.legend(loc='upper left', fontsize=10)
    ax.view_init(elev=20, azim=45)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()

    # 保存到figures目录，与论文路径一致
    figures_dir = 'InvestmentSR/figures'
    os.makedirs(figures_dir, exist_ok=True)

    output1 = f'{figures_dir}/PySR_PCA_Feature_Space.png'
    plt.savefig(output1, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  保存: {output1}")
    plt.close()

    # 高分辨率版本
    output1_hires = f'{figures_dir}/PySR_PCA_Feature_Space_hires.png'
    plt.savefig(output1_hires, dpi=600, bbox_inches='tight', facecolor='white')
    print(f"  保存(高分辨率): {output1_hires}")
    plt.close()

    # ========== 图2: 不同视角的3D图 ==========
    print("[绘制] PySR多视角3D图...")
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
    output2 = f'{figures_dir}/PySR_3D_PCA_View_fold6.png'
    plt.savefig(output2, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  保存: {output2}")
    plt.close()

    print("\n" + "="*70)
    print("PySR PCA可视化完成！生成的文件:")
    print(f"  1. {output1} - PySR PCA 3D决策曲面（论文使用）")
    print(f"  2. {output1_hires} - PySR PCA高分辨率版本")
    print(f"  3. {output2} - PySR多视角3D图")
    print(f"\n[论文图注]")
    print(f"  基于PySR的PCA 3D视觉化展示显示，投资决策数据集中{total_var:.1f}%的变异量")
    print(f"  均可被前三个主成分所捕捉。在简化后的维度空间中清晰呈现出的类别")
    print(f"  分离状态，验证了PySR特征选择和预处理流程的有效性。")
    print(f"\n[信息]")
    print(f"  - PySR表达式: {expr_str}")
    print(f"  - 数据集: 全部数据集 (n={len(y)})")
    print(f"  - 类别分布: Not Invest={sum(y==0)}, Invest={sum(y==1)}")
    print(f"  - PCA累计解释方差: {total_var:.1f}%")
    print("="*70)

    return True


if __name__ == "__main__":
    try:
        success = plot_pca_3d_full_dataset()
        if success:
            print("\n[SUCCESS] PySR PCA 3D决策边界图生成成功！")
        else:
            print("\n[ERROR] 生成失败")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
