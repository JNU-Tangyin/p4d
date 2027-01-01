#!/usr/bin/env python3
"""
PCA-based 3D Decision Boundary Visualization using PySR Results
使用PySR训练结果绘制PCA空间的3D决策曲面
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

# Set matplotlib parameters
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['axes.unicode_minus'] = False


def get_correct_pysr_expression(fold_number=2):
    """
    获取Fold 2的正确PySR表达式和阈值
    使用与论文匹配的结果：
    - 表达式: outputs/20260708_114127_Xu17nc/hall_of_fame.csv (复杂度22)
    - 阈值: results/investment_decision/fold2/f1_threshold_results_10fold.csv (0.44)
    """
    import pandas as pd

    # 1. 从fold2目录获取F1阈值和分数
    fold2_dir = f'results/investment_decision/fold{fold_number}'
    f1_file = os.path.join(fold2_dir, 'f1_threshold_results_10fold.csv')
    df_f1 = pd.read_csv(f1_file)
    threshold = df_f1['F1阈值'].iloc[0]
    f1_score = df_f1['F1_F1'].iloc[0]

    print(f"  从fold2目录读取阈值: {threshold}")
    print(f"  F1分数: {f1_score}")

    # 2. 从hall_of_fame.csv获取表达式（复杂度22，与论文匹配）
    hof_file = 'outputs/20260708_114127_Xu17nc/hall_of_fame.csv'
    df_hof = pd.read_csv(hof_file)
    complexity_22 = df_hof[df_hof['Complexity'] == 22]
    if not complexity_22.empty:
        correct_expression = complexity_22['Equation'].iloc[0]
    else:
        raise ValueError(f"无法在{hof_file}中找到复杂度22的表达式")

    print(f"  使用表达式: {correct_expression}")
    print(f"  表达式来源: {hof_file}")

    return correct_expression, threshold, f1_score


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

    # 解析表达式（不自动简化，避免数值问题）
    expr = sp.parse_expr(expr_str, evaluate=False)

    # 创建lambda函数
    symbols = [sp.symbols(f'x{i}') for i in range(X.shape[1])]
    func = sp.lambdify(symbols, expr, modules=['numpy'])

    # 评估（转置以匹配表达式中的x0, x1, x2...作为特征向量）
    try:
        # X是 (n_samples, n_features)
        # 表达式中的x0, x1, x2... 对应第0, 1, 2...个特征
        # 所以需要将X转置为 (n_features, n_samples)，然后展开传给函数
        results = func(*X.T)
        if np.iscomplexobj(results):
            results = np.real(results)
        # 处理可能的复数和无穷大
        results = np.nan_to_num(results, nan=0.0, posinf=0.0, neginf=0.0)
        return results
    except Exception as e:
        print(f"  表达式评估失败: {e}")
        import traceback
        traceback.print_exc()
        return np.zeros(X.shape[0])


def get_feature_mapping(fold_number):
    """从实验结果中加载特征映射
    表达式使用x0-x5，所以需要返回前6个特征

    Args:
        fold_number: fold编号

    Returns:
        feature_indices: 特征索引列表（原始数据中的列索引）
    """
    dataset_name = 'investment_decision'
    results_path = f'results/{dataset_name}/experiment_results_10fold.json'
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # JSON只有一个fold，索引为0
    fold_data = data['all_fold_results'][0]
    feature_mapping = fold_data['feature_mapping']

    # 表达式使用x0-x5，返回前7个特征的索引（Hall of Fame使用7个特征）
    feature_indices = [v['original_index'] for k, v in sorted(feature_mapping.items())[:7]]
    print(f"  Fold {fold_number}使用的特征索引: {feature_indices}")
    print(f"  特征数量: {len(feature_indices)} (Hall of Fame使用7个特征x0-x6)")
    return feature_indices


def plot_pca_3d_decision_surface(fold_number=2):
    """绘制PCA空间的3D决策边界 - PySR版本

    Args:
        fold_number: 使用的fold编号 (1-10)
    """
    print("="*70)
    print(f"PCA-based 3D决策边界可视化 (PySR) - Fold {fold_number}")
    print("="*70)

    # 1. 加载数据（使用augmentation）
    print("\n[步骤1] 加载数据集")
    dataset_name = 'investment_decision'
    X, y, df, config = load_and_preprocess_data(
        dataset_name=dataset_name,
        task_type='classification',
        do_feature_selection=False,
        apply_scaling=False,
        augmentation=True  # 使用augmentation
    )

    y = y.flatten()
    print(f"  样本数: {X.shape[0]}")
    print(f"  特征数: {X.shape[1]}")
    print(f"  类别分布: Not Invest={sum(y==0)}, Invest={sum(y==1)}")

    # 1.2 加载Fold 2的特征映射并选择正确的特征
    print(f"\n[步骤1.2] 加载Fold {fold_number}的特征映射")
    feature_indices = get_feature_mapping(fold_number)
    X_selected = X[:, feature_indices]
    print(f"  选择后的特征数: {X_selected.shape[1]}")

    # 1.2.5 在训练集上进行特征选择（与main.py保持一致，threshold=0.1）
    print(f"\n[步骤1.2.5] 在训练集上进行特征选择（threshold=0.1）")
    import pandas as pd

    # 从cv_splits获取train/test索引
    cv_splits_file = 'outputs/cv_splits_seed42_augmented.json'
    with open(cv_splits_file, 'r') as f:
        cv_splits = json.load(f)
    fold_key = f'fold_{fold_number-1}'
    train_indices_temp = np.array(cv_splits[fold_key]['train'])

    # 计算训练集特征与目标变量的相关性
    df_temp = pd.DataFrame(X_selected[train_indices_temp])  # (样本数×特征数)
    correlations = abs(df_temp.corrwith(pd.Series(y[train_indices_temp])))

    # 根据相关性选择特征（threshold=0.1，与main.py一致）
    selected_features = correlations > 0.1
    fs_selected_indices = [i for i, selected in enumerate(selected_features) if selected]

    print(f"  特征相关性: {correlations.values}")
    print(f"  选择的特征索引: {fs_selected_indices}")
    print(f"  选择后的特征数: {len(fs_selected_indices)}")

    # 应用特征选择
    X_selected = X_selected[:, fs_selected_indices]

    # 1.3 加载train/test划分（StratifiedGroupKFold）
    print(f"\n[步骤1.3] 加载StratifiedGroupKFold划分")
    cv_splits_file = 'outputs/cv_splits_seed42_augmented.json'
    with open(cv_splits_file, 'r') as f:
        cv_splits = json.load(f)

    # fold_1 对应 Fold 2（Python从0开始计数）
    fold_key = f'fold_{fold_number-1}'
    train_indices = np.array(cv_splits[fold_key]['train'])
    test_indices = np.array(cv_splits[fold_key]['test'])
    print(f"  训练集样本数: {len(train_indices)}")
    print(f"  测试集样本数: {len(test_indices)}")

    # 应用特征选择后的train/test划分
    X_train_selected = X_selected[train_indices]
    X_test_selected = X_selected[test_indices]
    print(f"  训练集形状: {X_train_selected.shape}, 测试集形状: {X_test_selected.shape}")

    # 1.4 对数据进行标准化（只在训练集上fit，避免数据泄露）
    print(f"\n[步骤1.4] 对数据进行标准化（只对训练集fit，避免数据泄露）")
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()

    # X_train_selected和X_test_selected已经是(样本数×特征数)格式
    # 直接进行标准化，然后转置为(特征数×样本数)格式供PySR使用
    X_train_for_eval = scaler.fit_transform(X_train_selected).T  # fit_transform后转置为(特征数×样本数)
    X_test_for_eval = scaler.transform(X_test_selected).T  # transform后转置为(特征数×样本数)

    print(f"  StandardScaler mean: {scaler.mean_}, scale: {scaler.scale_}")
    print(f"  训练集标准化后范围: [{X_train_for_eval.min():.3f}, {X_train_for_eval.max():.3f}]")
    print(f"  测试集标准化后范围: [{X_test_for_eval.min():.3f}, {X_test_for_eval.max():.3f}]")
    print(f"  训练集形状: {X_train_for_eval.shape}, 测试集形状: {X_test_for_eval.shape}")

    # 合并以便后续PCA（注意：PCA也需要只用训练集fit）
    y_train = y[train_indices]
    y_test = y[test_indices]

    # X_train_for_eval和X_test_for_eval已经是(特征数×样本数)格式
    # 转置为(样本数×特征数)格式供PCA使用
    X_train_for_pca_input = X_train_for_eval.T
    X_test_for_pca_input = X_test_for_eval.T
    print(f"  PCA输入数据形状: 训练集{X_train_for_pca_input.shape}, 测试集{X_test_for_pca_input.shape}")

    # 2. 使用正确的PySR表达式和阈值
    print(f"\n[步骤2] 使用Fold 2的正确PySR表达式和阈值")
    expr_str, optimal_threshold, f1_score = get_correct_pysr_expression(fold_number)
    print(f"  F1 Score: {f1_score:.3f}")

    # 3. 使用PySR表达式进行预测
    print(f"\n[步骤3] 使用PySR表达式进行预测（在标准化数据上）")
    y_train_pred_raw = evaluate_pysr_expression(expr_str, X_train_for_eval)
    y_test_pred_raw = evaluate_pysr_expression(expr_str, X_test_for_eval)

    # 使用sigmoid转换到[0,1]（与PySRRegressionModel.predict_proba一致）
    y_train_pred_proba = 1 / (1 + np.exp(-y_train_pred_raw))
    y_test_pred_proba = 1 / (1 + np.exp(-y_test_pred_raw))

    # 裁剪到有效范围
    y_train_pred_proba = np.clip(y_train_pred_proba, 0.0, 1.0)
    y_test_pred_proba = np.clip(y_test_pred_proba, 0.0, 1.0)

    # 使用训练时确定的最优阈值
    print(f"  使用最优阈值: {optimal_threshold:.3f}")
    y_train_pred_binary = (y_train_pred_proba >= optimal_threshold).astype(int)
    y_test_pred_binary = (y_test_pred_proba >= optimal_threshold).astype(int)

    # 计算准确率
    train_accuracy = np.mean(y_train_pred_binary == y_train)
    test_accuracy = np.mean(y_test_pred_binary == y_test)
    print(f"  PySR表达式训练集准确率: {train_accuracy:.3f}")
    print(f"  PySR表达式测试集准确率: {test_accuracy:.3f}")
    print(f"  训练集预测值范围（sigmoid后）: [{y_train_pred_proba.min():.3f}, {y_train_pred_proba.max():.3f}]")
    print(f"  测试集预测值范围（sigmoid后）: [{y_test_pred_proba.min():.3f}, {y_test_pred_proba.max():.3f}]")
    print(f"  训练集预测值范围（原始）: [{y_train_pred_raw.min():.3f}, {y_train_pred_raw.max():.3f}]")
    print(f"  测试集预测值范围（原始）: [{y_test_pred_raw.min():.3f}, {y_test_pred_raw.max():.3f}]")

    # 合并预测结果用于后续PCA可视化
    y_pred_raw = np.concatenate([y_train_pred_raw, y_test_pred_raw])
    y_pred_norm = np.concatenate([y_train_pred_proba, y_test_pred_proba])
    y_pred_binary = np.concatenate([y_train_pred_binary, y_test_pred_binary])
    # X_train_for_eval和X_test_for_eval是(特征数×样本数)格式，沿axis=1合并
    X_for_pca_merge = np.concatenate([X_train_for_eval, X_test_for_eval], axis=1)

    # 保存用于后续打印的预测值范围
    y_pred_min = y_train_pred_raw.min()
    y_pred_max = y_train_pred_raw.max()

    # 4. PCA降维到3D（使用表达式中的特征，只用训练集fit）
    print("\n[步骤4] PCA降维到3D（基于表达式中的特征，只用训练集fit）")
    # 只用训练集fit PCA，避免数据泄露
    pca_scaler = StandardScaler()
    X_train_for_pca = pca_scaler.fit_transform(X_train_for_pca_input)
    pca = PCA(n_components=3)
    pca.fit(X_train_for_pca)  # 只用训练集fit

    # 对训练集和测试集都进行transform
    X_train_for_pca = pca.transform(X_train_for_pca)
    X_test_for_pca = pca.transform(pca_scaler.transform(X_test_for_pca_input))

    # 合并用于可视化
    X_3d = np.concatenate([X_train_for_pca, X_test_for_pca], axis=0)

    print(f"  PC1解释方差: {pca.explained_variance_ratio_[0]:.1%}")
    print(f"  PC2解释方差: {pca.explained_variance_ratio_[1]:.1%}")
    print(f"  PC3解释方差: {pca.explained_variance_ratio_[2]:.1%}")
    print(f"  累计解释方差: {sum(pca.explained_variance_ratio_):.1%}")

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

    # 定义真实标签的mask（用于后续图表）
    mask_0 = y == 0  # Not Invest
    mask_1 = y == 1  # Invest

    # ========== 图1: 左右对比图（PySR预测 vs 真实标签）==========
    print("\n[绘制] 左右对比图（PySR预测 vs 真实标签）...")
    fig = plt.figure(figsize=(18, 8))

    # 左图：PySR预测结果
    ax1 = fig.add_subplot(121, projection='3d')

    # 按预测标签着色
    mask_pred_0 = y_pred_binary == 0
    mask_pred_1 = y_pred_binary == 1

    ax1.scatter(X_3d[mask_pred_0, 0], X_3d[mask_pred_0, 1], X_3d[mask_pred_0, 2],
               c='red', marker='o', s=100, alpha=0.9,
               edgecolors='darkred', linewidths=1.5, label='Not Invest (Predicted)')
    ax1.scatter(X_3d[mask_pred_1, 0], X_3d[mask_pred_1, 1], X_3d[mask_pred_1, 2],
               c='blue', marker='^', s=100, alpha=0.9,
               edgecolors='darkblue', linewidths=1.5, label='Invest (Predicted)')

    ax1.set_xlabel('PC1', fontsize=11)
    ax1.set_ylabel('PC2', fontsize=11)
    ax1.set_zlabel('PC3', fontsize=11)
    ax1.set_title(f'PySR Predicted Classification\n(Test ACC={test_accuracy:.3f})',
                 fontsize=13, fontweight='bold')
    ax1.legend(loc='upper left', fontsize=9)
    ax1.view_init(elev=20, azim=45)
    ax1.grid(True, alpha=0.3)

    # 右图：真实标签
    ax2 = fig.add_subplot(122, projection='3d')

    # 按真实标签着色
    mask_true_0 = y == 0
    mask_true_1 = y == 1

    ax2.scatter(X_3d[mask_true_0, 0], X_3d[mask_true_0, 1], X_3d[mask_true_0, 2],
               c='red', marker='o', s=100, alpha=0.9,
               edgecolors='darkred', linewidths=1.5, label='Not Invest (Actual)')
    ax2.scatter(X_3d[mask_true_1, 0], X_3d[mask_true_1, 1], X_3d[mask_true_1, 2],
               c='blue', marker='^', s=100, alpha=0.9,
               edgecolors='darkblue', linewidths=1.5, label='Invest (Actual)')

    ax2.set_xlabel('PC1', fontsize=11)
    ax2.set_ylabel('PC2', fontsize=11)
    ax2.set_zlabel('PC3', fontsize=11)
    ax2.set_title(f'True Labels\n(Fold 2, F1={f1_score:.3f})',
                 fontsize=13, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=9)
    ax2.view_init(elev=20, azim=45)
    ax2.grid(True, alpha=0.3)

    plt.suptitle(f'PCA 3D Visualization: PySR Prediction vs True Labels (StratifiedGroupKFold + Augmentation)\n' +
                 f'Fold 2 Expression: {expr_str}',
                 fontsize=12, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # 使用统一路径配置
    output_dir = IMAGE_PATHS['pysr_pca_analysis']
    os.makedirs(output_dir, exist_ok=True)

    output1 = os.path.join(output_dir, f'PySR_PCA_3D_Comparison_Fold{fold_number}.png')
    plt.savefig(output1, dpi=300, bbox_inches='tight')
    print(f"  保存: {output1}")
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
    output2 = os.path.join(output_dir, f'PySR_PCA_3D_Multi_View_Fold{fold_number}.png')
    plt.savefig(output2, dpi=300, bbox_inches='tight')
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
    output3 = os.path.join(output_dir, f'PySR_PCA_2D_Decision_Boundary_Fold{fold_number}.png')
    plt.savefig(output3, dpi=300, bbox_inches='tight')
    print(f"  保存: {output3}")
    plt.close()

    # ========== 图4: 只有散点的3D图 ==========
    print("[绘制] 3D散点图（无决策曲面）...")
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')

    ax.scatter(X_3d[mask_0, 0], X_3d[mask_0, 1], X_3d[mask_0, 2],
               c='red', marker='o', s=80, alpha=0.7, label='Not Invest (Class 0)')
    ax.scatter(X_3d[mask_1, 0], X_3d[mask_1, 1], X_3d[mask_1, 2],
               c='blue', marker='^', s=80, alpha=0.7, label='Invest (Class 1)')

    ax.set_xlabel('PC1', fontsize=12)
    ax.set_ylabel('PC2', fontsize=12)
    ax.set_zlabel('PC3', fontsize=12)
    ax.set_title('3D Scatter Plot - PCA Space', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=10)
    ax.view_init(elev=20, azim=45)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    output4 = os.path.join(output_dir, f'PySR_PCA_3D_Scatter_Fold{fold_number}.png')
    plt.savefig(output4, dpi=300, bbox_inches='tight')
    print(f"  保存: {output4}")
    plt.close()

    print("\n" + "="*70)
    print("完成！生成的文件:")
    print(f"  1. {output1} - 左右对比图（推荐，直观展示预测vs真实）")
    print(f"  2. {output2} - 多视角3D图")
    print(f"  3. {output3} - 2D等高线决策边界")
    print(f"  4. {output4} - 3D散点图")
    print(f"\n[PySR信息]")
    print(f"  - PySR表达式: {expr_str}")
    print(f"  - Fold: 2, F1: {f1_score:.3f}")
    print(f"  - 训练集准确率: {train_accuracy:.3f}, 测试集准确率: {test_accuracy:.3f}")
    print(f"  - PCA累计解释方差: {sum(pca.explained_variance_ratio_):.1%}")
    print(f"  - 训练集预测值范围（sigmoid后）: [{y_train_pred_proba.min():.3f}, {y_train_pred_proba.max():.3f}]")
    print(f"  - 测试集预测值范围（sigmoid后）: [{y_test_pred_proba.min():.3f}, {y_test_pred_proba.max():.3f}]")
    print("="*70)

    return True


if __name__ == "__main__":
    try:
        # 使用Fold 2（F1=1.0的表达式，论文用这个）
        fold_number = 2
        success = plot_pca_3d_decision_surface(fold_number=fold_number)
        if success:
            print("\n[SUCCESS] PCA-based 3D决策边界图生成成功！")
        else:
            print("\n[ERROR] 生成失败")
    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
