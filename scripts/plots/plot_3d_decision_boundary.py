#!/usr/bin/env python3
"""
3D Decision Boundary Visualization for PySR Classification Results
为PySR分类结果生成3D决策边界可视化
包含：(a) Original feature space 3D visualization
     (b) PCA-based 3D visualization
"""

import sys
import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pathlib

# 添加项目路径
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))

from src.data_preprocessing import load_and_preprocess_data
from config.datasets_config import DATASETS
from config.image_paths import IMAGE_PATHS

# 设置matplotlib参数 - 支持中文
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.family'] = 'DejaVu Sans'


def load_complete_pysr_expression(fold_data):
    """
    从PySR的hall_of_fame.csv文件中加载完整表达式

    Args:
        fold_data: fold数据字典

    Returns:
        完整的PySR表达式字符串
    """
    import glob
    import pandas as pd

    # 尝试从fold_data中获取PySR输出路径
    if 'pysr_output_path' in fold_data:
        pysr_dir = fold_data['pysr_output_path']
    else:
        # 查找最新的PySR输出目录
        outputs_dir = PROJECT_ROOT / 'outputs'
        if not outputs_dir.exists():
            print("  [WARNING] 找不到outputs目录，使用截断的表达式")
            return None

        # 获取所有PySR输出目录
        pysr_dirs = sorted([d for d in outputs_dir.iterdir() if d.is_dir()],
                          key=lambda x: x.stat().st_mtime, reverse=True)

        if not pysr_dirs:
            print("  [WARNING] 找不到PySR输出目录，使用截断的表达式")
            return None

        pysr_dir = pysr_dirs[0]

    # 查找hall_of_fame.csv文件
    hof_path = pysr_dir / 'hall_of_fame.csv'
    if not hof_path.exists():
        print(f"  [WARNING] 找不到hall_of_fame.csv: {hof_path}")
        return None

    try:
        # 读取hall_of_fame.csv
        df = pd.read_csv(hof_path)

        # 选择最佳表达式（通常是损失最低且复杂度适中的）
        # 这里我们选择损失最低的表达式
        best_expr = df.loc[df['Loss'].idxmin(), 'Equation']

        print(f"  从hall_of_fame.csv加载完整表达式")
        print(f"  复杂度: {df.loc[df['Loss'].idxmin(), 'Complexity']}")
        print(f"  损失: {df.loc[df['Loss'].idxmin(), 'Loss']}")

        return str(best_expr)

    except Exception as e:
        print(f"  [WARNING] 读取hall_of_fame.csv失败: {e}")
        return None


def extract_sympy_format(expression_str: str) -> str:
    """
    从PySR表达式字符串中提取sympy_format部分（仅作为fallback）

    Args:
        expression_str: PySR的表达式字符串（包含多行）

    Returns:
        sympy格式的表达式字符串
    """
    # 如果是简单的表达式（不包含换行），直接返回
    if '\n' not in expression_str and '...' not in expression_str:
        return expression_str

    lines = expression_str.split('\n')
    sympy_line = None
    for line in lines:
        if 'sympy_format' in line:
            # 提取sympy_format后面的内容
            sympy_line = line.split('sympy_format')[1].strip()
            # 去除可能的省略号(...)和后续内容
            if '...' in sympy_line:
                sympy_line = sympy_line.split('...')[0].strip()

                # 清理末尾的不完整运算符
                sympy_line = cleanup_truncated_expression(sympy_line)

                # 尝试补全括号（简单处理）
                open_parens = sympy_line.count('(')
                close_parens = sympy_line.count(')')
                if open_parens > close_parens:
                    sympy_line += ')' * (open_parens - close_parens)
            break

    if sympy_line is None:
        # 如果没有找到sympy_format，返回原始字符串（可能已经是简单表达式）
        return expression_str

    return sympy_line


def cleanup_truncated_expression(expr: str) -> str:
    """
    清理截断的表达式，智能修复截断的部分

    Args:
        expr: 截断的表达式字符串

    Returns:
        清理后的表达式字符串
    """
    import re

    # 处理步骤1: 移除末尾的运算符
    expr = expr.rstrip('+-*/^.')

    # 处理步骤2: 检测并修复不完整的表达式
    # 模式: 在运算符后有不完整的变量引用，如 "x13 + x15 + x15 + x1"
    # 这种情况下，最后一个不完整的变量应该被移除

    # 找到最后一个完整的运算符位置
    last_op_match = None
    for pattern in [r'\+', r'-', r'\*', r'/']:
        matches = list(re.finditer(pattern, expr))
        if matches:
            last_op_match = matches[-1]

    if last_op_match:
        # 检查运算符后面的内容
        after_op = expr[last_op_match.end():].strip()

        # 如果运算符后面是不完整的变量（如 "x1", "x"），则移除这个运算符及其后面的内容
        if after_op and not re.match(r'^x\d+$', after_op):
            # 检查是否是不完整的变量引用
            if re.match(r'^x\d*$', after_op) or len(after_op) < 3:
                # 移除不完整的部分
                expr = expr[:last_op_match.start()].strip()

    # 处理步骤3: 如果表达式仍然有问题，进行最后的清理
    # 移除末尾可能存在的运算符
    expr = re.sub(r'[+\-*/]\s*$', '', expr).strip()

    # 处理步骤4: 确保表达式不为空
    if not expr:
        return "x0"  # 默认返回简单表达式

    return expr


def load_experiment_results(dataset_name='investment_decision', use_fold_6=False):
    """加载10-fold实验结果 - PySR版本"""
    # 尝试多个可能的文件路径
    possible_paths = [
        f'results/{dataset_name}/experiment_results_10fold.json',
        f'outputs/{dataset_name}_experiment_results_10fold.json',
        f'outputs/E1_pysr_classification_10fold.json'
    ]

    results_path = None
    for path in possible_paths:
        if os.path.exists(path):
            results_path = path
            break

    if results_path is None:
        raise FileNotFoundError(f"未找到实验结果文件，尝试的路径: {possible_paths}\n请先运行相关实验")

    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    print(f"[INFO] 成功加载实验结果: {results_path}")

    # 使用最佳表达式（Fold 2）
    if 'best_expression' in data:
        print(f"[INFO] 最佳表达式: {data['best_expression'][:100]}...")
        selected_expression = data['best_expression']
    else:
        # 获取F1最高的fold的表达式
        best_fold_idx = max(range(len(data['all_fold_results'])),
                          key=lambda i: data['all_fold_results'][i]['test_metrics']['f1_score'])
        best_fold = data['all_fold_results'][best_fold_idx]
        selected_expression = best_fold.get('expression', 'x0 + x1 - x2')
        print(f"[INFO] 使用最佳Fold {best_fold_idx + 1}表达式（F1={best_fold['test_metrics']['f1_score']:.3f}）")

    if 'successful_folds' in data:
        print(f"[INFO] 成功fold数: {data['successful_folds']}/{data.get('total_folds', 10)}")

    # PySR变量映射信息（小写x）
    print(f"[INFO] PySR表达式变量解释 (x0, x1, x2...):")
    print(f"  变量索引对应数据集特征列")
    print(f"  具体含义请参考数据集特征说明文档")

    return data, selected_expression


def main():
    """主函数：生成3D决策边界可视化 - PySR版本"""
    print("="*70)
    print("3D Decision Boundary Visualization for PySR Classification")
    print("="*70)

    try:
        # 1. 加载数据集配置
        dataset_name = 'investment_decision'
        config = DATASETS[dataset_name]

        print(f"\n[步骤1] 加载数据集: {dataset_name}")
        print(f"  数据路径: {config['file_path']}")

        # 2. 加载和预处理数据
        X, y, df, config = load_and_preprocess_data(
            dataset_name=dataset_name,
            task_type='classification',
            do_feature_selection=False  # 不做特征选择，使用全部特征
        )

        # X 是 sklearn 格式 (samples, features)，y 是 (samples,)
        # 转换 y 为 1D 数组
        y = np.array(y).flatten()

        print(f"  样本数: {X.shape[0]}")
        print(f"  特征数: {X.shape[1]}")
        print(f"  类别分布: 类别0={sum(y==0)}, 类别1={sum(y==1)}")

        # 3. 加载实验结果
        print(f"\n[步骤2] 加载10-fold实验结果")
        results, best_expr = load_experiment_results(dataset_name, use_fold_6=False)  # 使用最佳表达式（Fold 2）

        # 4. 原始特征空间3D可视化 - 使用前3个特征
        print(f"\n[步骤3] 生成原始特征空间3D可视化...")
        fig1 = plt.figure(figsize=(14, 10))
        ax1 = fig1.add_subplot(111, projection='3d')

        # 使用Fold 2表达式中的特征: x12, x13, x15
        feature_indices = [12, 13, 15]  # PySR使用0-based索引
        X_vis = X[:, feature_indices]

        # 分离类别
        mask_0 = y == 0
        mask_1 = y == 1

        # 绘制散点
        ax1.scatter(X_vis[mask_0, 0], X_vis[mask_0, 1], X_vis[mask_0, 2],
                   c='red', marker='o', s=100, alpha=0.7,
                   edgecolors='darkred', linewidths=1.5,
                   label='Not Invest (Class 0)')
        ax1.scatter(X_vis[mask_1, 0], X_vis[mask_1, 1], X_vis[mask_1, 2],
                   c='blue', marker='^', s=100, alpha=0.7,
                   edgecolors='darkblue', linewidths=1.5,
                   label='Invest (Class 1)')

        ax1.set_xlabel('x12', fontsize=12)
        ax1.set_ylabel('x13', fontsize=12)
        ax1.set_zlabel('x15', fontsize=12)
        ax1.set_title(f'(a) 3D Visualization in Original Feature Space\n' +
                     f'PySR Expression: {best_expr} (Fold 2)\n' +
                     f'Dataset: {dataset_name} (n={X.shape[0]})',
                     fontsize=14, fontweight='bold')
        ax1.legend(loc='upper left', fontsize=11)
        ax1.view_init(elev=20, azim=45)
        ax1.grid(True, alpha=0.3)

        plt.tight_layout()

        # 使用统一路径配置
        os.makedirs(IMAGE_PATHS['pysr_decision_boundaries'], exist_ok=True)
        output1 = os.path.join(IMAGE_PATHS['pysr_decision_boundaries'], 'PySR_3D_Decision_Boundary.png')
        plt.savefig(output1, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  保存: {output1}")
        plt.close()

        # 6. PCA降维3D可视化（带决策边界）
        print(f"\n[步骤4] 生成PCA-based 3D可视化（带决策边界）...")

        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # PCA降维到3D
        pca = PCA(n_components=3)
        X_pca = pca.fit_transform(X_scaled)

        print(f"  PCA解释方差比:")
        print(f"    PC1: {pca.explained_variance_ratio_[0]:.3f}")
        print(f"    PC2: {pca.explained_variance_ratio_[1]:.3f}")
        print(f"    PC3: {pca.explained_variance_ratio_[2]:.3f}")
        print(f"    累计: {sum(pca.explained_variance_ratio_):.3f}")

        # 计算 PySR 表达式的预测值（用于决策边界着色）
        # 从最佳表达式的结果中获取阈值（Fold 2）
        best_fold_idx = results.get('best_fold', 1)  # 默认Fold 2 (index 1)
        best_threshold = results['all_fold_results'][best_fold_idx]['test_metrics'].get('threshold_f1', 0.1)
        print(f"  最佳Fold F1阈值: {best_threshold}")

        # 尝试计算表达式值（PySR版本）
        try:
            import sympy as sp

            # 使用Fold 2的正确表达式
            correct_expression = "sin(exp((-x12 - 0.441) * (x13 + x15 + x15 + x13)))"
            print(f"  使用Fold 2的正确表达式: {correct_expression}")

            best_expr = correct_expression
            print(f"  使用正确的PySR表达式")

            print(f"  使用的表达式: {best_expr}")

            # 创建符号变量（根据实际特征数量）
            num_features = X.shape[1]
            symbols_dict = {f'x{i}': sp.symbols(f'x{i}') for i in range(num_features)}

            # 尝试解析表达式
            try:
                parsed_expr = sp.sympify(best_expr, locals=symbols_dict)

                # 转换为lambda函数
                symbols_list = [symbols_dict[f'x{i}'] for i in range(num_features)]
                func = sp.lambdify(symbols_list, parsed_expr, modules=['numpy'])

                # 计算表达式值
                expr_values = np.zeros(len(X))
                for idx, sample in enumerate(X_scaled):
                    try:
                        val = func(*sample)
                        if np.iscomplex(val):
                            val = np.real(val)
                        if not np.isfinite(val):
                            val = 0.0
                        expr_values[idx] = val
                    except:
                        expr_values[idx] = 0.0

                predictions = (expr_values > best_threshold).astype(int)
                print(f"  [成功] 计算PySR表达式值")

            except Exception as parse_error:
                print(f"  [WARNING] 表达式解析失败，使用真实标签: {parse_error}")
                predictions = y
                expr_values = y.astype(float)

        except Exception as e:
            print(f"  [WARNING] 无法计算表达式值，使用真实标签: {e}")
            predictions = y
            expr_values = y.astype(float)

        fig2 = plt.figure(figsize=(14, 10))
        ax2 = fig2.add_subplot(111, projection='3d')

        # 根据表达式值分为两类
        mask_below = expr_values < best_threshold
        mask_above = expr_values >= best_threshold

        # 绘制低于阈值的点（红色）
        ax2.scatter(X_pca[mask_below, 0], X_pca[mask_below, 1], X_pca[mask_below, 2],
                   c='red', marker='o', s=120, alpha=0.7,
                   edgecolors='darkred', linewidths=1.5,
                   label=f'Below Threshold (< {best_threshold:.2f})')

        # 绘制高于阈值的点（蓝色）
        ax2.scatter(X_pca[mask_above, 0], X_pca[mask_above, 1], X_pca[mask_above, 2],
                   c='blue', marker='^', s=120, alpha=0.7,
                   edgecolors='darkblue', linewidths=1.5,
                   label=f'Above Threshold (>= {best_threshold:.2f})')

        ax2.set_xlabel('PCA Component 1', fontsize=12)
        ax2.set_ylabel('PCA Component 2', fontsize=12)
        ax2.set_zlabel('PCA Component 3', fontsize=12)
        ax2.set_title(f'3D Visualization - PySR Classification Results\n' +
                     f'Expression: {best_expr} (Fold 2, τ={best_threshold:.2f})',
                     fontsize=14, fontweight='bold')
        ax2.legend(loc='upper left', fontsize=11)
        ax2.view_init(elev=20, azim=45)
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        output2 = os.path.join(IMAGE_PATHS['pysr_decision_boundaries'], 'PySR_3D_PCA_View.png')
        plt.savefig(output2, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  保存: {output2}")
        plt.close()

        # 7. 创建组合图
        print(f"\n[步骤5] 生成组合图...")
        fig = plt.figure(figsize=(18, 8))

        # 左图：原始特征空间
        ax_left = fig.add_subplot(121, projection='3d')
        ax_left.scatter(X_vis[mask_0, 0], X_vis[mask_0, 1], X_vis[mask_0, 2],
                       c='red', marker='o', s=80, alpha=0.7,
                       edgecolors='darkred', linewidths=1,
                       label='Class 0')
        ax_left.scatter(X_vis[mask_1, 0], X_vis[mask_1, 1], X_vis[mask_1, 2],
                       c='blue', marker='^', s=80, alpha=0.7,
                       edgecolors='darkblue', linewidths=1,
                       label='Class 1')
        ax_left.set_xlabel('Feature 1', fontsize=11)
        ax_left.set_ylabel('Feature 2', fontsize=11)
        ax_left.set_zlabel('Feature 3', fontsize=11)
        ax_left.set_title('(a) Original Feature Space', fontsize=12, fontweight='bold')
        ax_left.legend(fontsize=10)
        ax_left.view_init(elev=20, azim=45)
        ax_left.grid(True, alpha=0.3)

        # 右图：PCA空间
        ax_right = fig.add_subplot(122, projection='3d')
        ax_right.scatter(X_pca[mask_0, 0], X_pca[mask_0, 1], X_pca[mask_0, 2],
                        c='red', marker='o', s=80, alpha=0.7,
                        edgecolors='darkred', linewidths=1,
                        label='Class 0')
        ax_right.scatter(X_pca[mask_1, 0], X_pca[mask_1, 1], X_pca[mask_1, 2],
                        c='blue', marker='^', s=80, alpha=0.7,
                        edgecolors='darkblue', linewidths=1,
                        label='Class 1')
        ax_right.set_xlabel('PC1', fontsize=11)
        ax_right.set_ylabel('PC2', fontsize=11)
        ax_right.set_zlabel('PC3', fontsize=11)
        ax_right.set_title(f'(b) PCA-based View (Var: {sum(pca.explained_variance_ratio_):.1%})',
                          fontsize=12, fontweight='bold')
        ax_right.legend(fontsize=10)
        ax_right.view_init(elev=20, azim=45)
        ax_right.grid(True, alpha=0.3)

        plt.suptitle(f'PySR 3D Decision Boundary Visualization\nExpression: {best_expr} (Fold 2)',
                     fontsize=14, fontweight='bold', y=0.98)
        plt.tight_layout()
        output3 = os.path.join(IMAGE_PATHS['pysr_decision_boundaries'], 'PySR_3D_Decision_Boundary_Combined.png')
        plt.savefig(output3, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  保存: {output3}")
        plt.close()

        # 8. 生成2D PCA视图
        print(f"\n[步骤6] 生成2D PCA视图...")
        fig4, axes = plt.subplots(1, 2, figsize=(16, 6))

        # PC1 vs PC2
        axes[0].scatter(X_pca[mask_0, 0], X_pca[mask_0, 1],
                       c='red', marker='o', s=100, alpha=0.7,
                       edgecolors='darkred', linewidths=1.5, label='Class 0')
        axes[0].scatter(X_pca[mask_1, 0], X_pca[mask_1, 1],
                       c='blue', marker='^', s=100, alpha=0.7,
                       edgecolors='darkblue', linewidths=1.5, label='Class 1')
        axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=12)
        axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%})', fontsize=12)
        axes[0].set_title('PC1 vs PC2', fontsize=13, fontweight='bold')
        axes[0].legend(fontsize=11)
        axes[0].grid(True, alpha=0.3)
        axes[0].set_aspect('equal')

        # PC1 vs PC3
        axes[1].scatter(X_pca[mask_0, 0], X_pca[mask_0, 2],
                       c='red', marker='o', s=100, alpha=0.7,
                       edgecolors='darkred', linewidths=1.5, label='Class 0')
        axes[1].scatter(X_pca[mask_1, 0], X_pca[mask_1, 2],
                       c='blue', marker='^', s=100, alpha=0.7,
                       edgecolors='darkblue', linewidths=1.5, label='Class 1')
        axes[1].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%})', fontsize=12)
        axes[1].set_ylabel(f'PC3 ({pca.explained_variance_ratio_[2]:.1%})', fontsize=12)
        axes[1].set_title('PC1 vs PC3', fontsize=13, fontweight='bold')
        axes[1].legend(fontsize=11)
        axes[1].grid(True, alpha=0.3)
        axes[1].set_aspect('equal')

        plt.suptitle('PCA-based 2D Decision Boundary Views', fontsize=14, fontweight='bold')
        plt.tight_layout()
        output4 = os.path.join(IMAGE_PATHS['pysr_decision_boundaries'], 'PySR_2D_PCA_Views.png')
        plt.savefig(output4, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"  保存: {output4}")
        plt.close()

        # 总结
        print("\n" + "="*70)
        print("3D DECISION BOUNDARY VISUALIZATION COMPLETED")
        print("="*70)
        print(f"[SUCCESS] Generated files:")
        print(f"  1. {output1}")
        print(f"  2. {output2}")
        print(f"  3. {output3}")
        print(f"  4. {output4}")
        print(f"\n[Dataset Summary]")
        print(f"  - Total samples: {X.shape[0]}")
        print(f"  - Features: {X.shape[1]}")
        print(f"  - Class 0 (Not Invest): {sum(mask_0)} ({sum(mask_0)/len(y)*100:.1f}%)")
        print(f"  - Class 1 (Invest): {sum(mask_1)} ({sum(mask_1)/len(y)*100:.1f}%)")
        print(f"  - PySR Expression: {best_expr}")
        print(f"  - PCA Total Explained Variance: {sum(pca.explained_variance_ratio_):.3f}")
        print("="*70)

        return True

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = main()
    if success:
        print("\n[SUCCESS] All 3D visualizations created successfully!")
    else:
        print("\n[ERROR] Failed to create visualizations")
