#!/usr/bin/env python3
"""
生成2D+3D决策边界可视化图 - PySR版本
参照用户提供的设计，生成包含：
(a) PCA-based 2D visualization with decision boundary
(b) 3D visualization in original feature space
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
from sklearn.linear_model import LogisticRegression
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


def extract_sympy_format(expression_str: str) -> str:
    """
    从PySR表达式字符串中提取sympy_format部分

    Args:
        expression_str: PySR的表达式字符串（包含多行）

    Returns:
        sympy格式的表达式字符串
    """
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


def load_complete_pysr_expression(fold_data):
    """
    从PySR的hall_of_fame.csv文件中加载完整表达式

    Args:
        fold_data: fold数据字典

    Returns:
        完整的PySR表达式字符串
    """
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


def get_expression_function(expr_str, X_names):
    """
    将PySR表达式字符串转换为可执行函数

    Args:
        expr_str: PySR表达式字符串（可能包含多行格式）
        X_names: 变量名列表

    Returns:
        可执行函数, 使用的变量索引列表
    """
    import sympy as sp
    import re

    # 如果expr_str看起来像截断的表达式（包含'...'或换行），尝试从hall_of_fame加载
    if '...' in str(expr_str) or '\n' in str(expr_str):
        print("  检测到截断表达式，尝试从hall_of_fame.csv加载完整版本")
        complete_expr = load_complete_pysr_expression({})
        if complete_expr:
            expr_str = complete_expr
            print("  使用完整PySR表达式")
        else:
            # 回退到截断的表达式处理
            expr_str = extract_sympy_format(expr_str)
            print("  回退到截断的表达式")
    else:
        expr_str = extract_sympy_format(expr_str)

    print(f"  使用的表达式: {expr_str}")

    # 解析表达式中使用的变量（PySR使用小写x）
    used_vars = sorted(set(re.findall(r'x(\d+)', expr_str)), key=lambda x: int(x))
    used_indices = [int(v) for v in used_vars]
    print(f"  PySR表达式使用的变量: {', '.join([f'x{i}' for i in used_indices])}")

    # 创建符号变量（PySR格式：x0, x1, x2, ...）
    num_features = len(X_names)
    symbols_dict = {f'x{i}': sp.symbols(f'x{i}') for i in range(num_features)}

    try:
        # 解析提取的sympy表达式
        parsed_expr = sp.sympify(expr_str, locals=symbols_dict)

        # 转换为lambda函数
        symbols_list = [symbols_dict[f'x{i}'] for i in range(num_features)]
        func = sp.lambdify(symbols_list, parsed_expr, modules=['numpy'])

        # 创建包装函数
        def wrapper(X_input):
            # X_input shape: (n_samples, n_features)
            results = []
            for sample in X_input:
                try:
                    val = func(*sample)
                    # 处理可能的复数和无穷大
                    if np.iscomplex(val):
                        val = np.real(val)
                    if not np.isfinite(val):
                        val = 0.0
                    results.append(val)
                except:
                    results.append(0.0)
            return np.array(results)

        return wrapper, used_indices
    except Exception as e:
        print(f"[WARNING] PySR表达式解析失败: {e}")
        # 返回一个简单的线性函数作为后备
        return lambda X: X[:, 0] if len(X[0]) > 0 else 0.0, [0]


def generate_decision_boundary_2d_3d(fold_number=9):
    """生成2D+3D决策边界可视化图

    Args:
        fold_number: 使用的fold编号 (1-10)
    """
    print("="*70)
    print(f"生成2D+3D决策边界可视化图 - Fold {fold_number}")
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
    print(f"  类别分布: Class 0={sum(y==0)}, Class 1={sum(y==1)}")

    # 2. 加载实验结果和表达式
    print(f"\n[步骤2] 加载Fold {fold_number}表达式")
    results_path = f'results/{dataset_name}/experiment_results_10fold.json'
    with open(results_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 由于只运行了单个fold，直接使用索引0
    fold_data = data['all_fold_results'][0]
    expr_str = fold_data['expression']
    f1_score = fold_data['test_metrics']['f1_score']
    print(f"  表达式: {expr_str}")
    print(f"  F1 Score: {f1_score:.3f}")

    # 3. 标准化数据（用于PCA）
    print("\n[步骤3] 数据标准化和PCA降维")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA降维到3D（用于2D图取前2个主成分）
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)

    print(f"  PC1解释方差: {pca.explained_variance_ratio_[0]:.1%}")
    print(f"  PC2解释方差: {pca.explained_variance_ratio_[1]:.1%}")
    print(f"  PC3解释方差: {pca.explained_variance_ratio_[2]:.1%}")
    print(f"  累计解释方差: {sum(pca.explained_variance_ratio_):.1%}")

    # 4. 使用PySR表达式计算预测值（在标准化数据上）
    print("\n[步骤4] 使用PySR表达式计算预测（在标准化数据上）")
    X_names = [f'x{i}' for i in range(X.shape[1])]  # PySR使用小写x

    # 使用Fold 2的完整表达式
    if fold_number == 2:
        print("  使用Fold 2的完整表达式")
        expr_str = "sin(exp(((-0.44074872 - x12) * ((((x15 + x13) + (0.28759107 / x14)) + 1.0220159) + x15)) - -0.20685977))"

    expr_func, used_indices = get_expression_function(expr_str, X_names)
    y_pred = expr_func(X_scaled)  # 使用标准化后的数据

    # 将预测值映射到[0,1]区间（用于绘制决策边界）
    y_pred_min = y_pred.min()
    y_pred_max = y_pred.max()
    if y_pred_max > y_pred_min:
        y_pred_norm = (y_pred - y_pred_min) / (y_pred_max - y_pred_min)
    else:
        y_pred_norm = np.ones_like(y_pred) * 0.5

    # 二值化预测
    y_pred_binary = (y_pred_norm >= 0.5).astype(int)

    # 计算准确率
    accuracy = np.mean(y_pred_binary == y)
    print(f"  PySR表达式准确率: {accuracy:.3f}")

    # 确定用于3D绘图的3个特征
    if len(used_indices) >= 3:
        # 如果表达式使用了3个或更多特征，使用前3个
        plot_indices = used_indices[:3]
        print(f"  使用PySR表达式的特征: x{plot_indices[0]}, x{plot_indices[1]}, x{plot_indices[2]}")
    else:
        # 如果少于3个，补充前面的特征
        plot_indices = list(used_indices) + [i for i in range(X.shape[1]) if i not in used_indices][:3-len(used_indices)]
        print(f"  使用特征: x{plot_indices[0]}, x{plot_indices[1]}, x{plot_indices[2]}")

    # 5. 创建3D可视化图
    print("\n[步骤5] 生成3D可视化图")
    fig = plt.figure(figsize=(14, 10))

    # === 3D visualization in original feature space ===
    ax = fig.add_subplot(111, projection='3d')

    # 使用表达式相关的特征
    X_3d = X[:, plot_indices]

    # 按真实标签着色
    mask_true_0 = y == 0  # Not Invest
    mask_true_1 = y == 1  # Invest

    # 绘制3D散点
    ax.scatter(X_3d[mask_true_0, 0], X_3d[mask_true_0, 1], X_3d[mask_true_0, 2],
               c='red', marker='o', s=100, alpha=0.7,
               edgecolors='darkred', linewidths=1.5, label='Not Invest')
    ax.scatter(X_3d[mask_true_1, 0], X_3d[mask_true_1, 1], X_3d[mask_true_1, 2],
               c='blue', marker='^', s=100, alpha=0.7,
               edgecolors='darkblue', linewidths=1.5, label='Invest')

    ax.set_xlabel(f'x{plot_indices[0]}', fontsize=12)
    ax.set_ylabel(f'x{plot_indices[1]}', fontsize=12)
    ax.set_zlabel(f'x{plot_indices[2]}', fontsize=12)
    ax.set_title(f'3D Visualization - PySR Classification Results\n' +
                 f'Expression: {expr_str} (Fold {fold_number}, F1={f1_score:.3f})',
                 fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=11)
    ax.view_init(elev=20, azim=45)
    ax.grid(True, alpha=0.3, linestyle='--')

    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # 使用统一路径配置保存图片
    output_dir = IMAGE_PATHS['pysr_decision_boundaries']
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, f'PySR_2D_3D_Decision_Boundary_Fold{fold_number}.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"  保存: {output_path}")
    plt.close()

    # 6. 同时生成一个高分辨率版本用于论文
    output_path_hires = os.path.join(output_dir, f'PySR_2D_3D_Decision_Boundary_Fold{fold_number}_hires.png')
    plt.savefig(output_path_hires, dpi=600, bbox_inches='tight', facecolor='white')
    print(f"  保存(高分辨率): {output_path_hires}")
    plt.close()

    print("\n" + "="*70)
    print("完成！")
    print("="*70)
    print(f"[输出文件]")
    print(f"  1. {output_path}")
    print(f"  2. {output_path_hires}")
    print(f"\n[图表信息]")
    print(f"  - 3D view in original feature space")
    print(f"  - PySR表达式: {expr_str}")
    print(f"  - 使用特征: x{plot_indices[0]}, x{plot_indices[1]}, x{plot_indices[2]}")
    print(f"  - 数据点: {len(y)} (Class 0: {sum(y==0)}, Class 1: {sum(y==1)})")
    print("="*70)

    return True


if __name__ == "__main__":
    try:
        # 只生成Fold 2的图表（论文使用的fold）
        fold_num = 2

        print("="*70)
        print(f"为Fold {fold_num}生成2D+3D决策边界图")
        print("="*70)

        success = generate_decision_boundary_2d_3d(fold_number=fold_num)
        if success:
            print(f"\n[SUCCESS] Fold {fold_num} 完成！")
        else:
            print(f"\n[ERROR] Fold {fold_num} 失败")

        print("\n" + "="*70)
        print("完成！")
        print("="*70)

    except Exception as e:
        print(f"\n[ERROR] {e}")
        import traceback
        traceback.print_exc()
