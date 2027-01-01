"""
使用解析方法计算PySR回归公式的边际效应
基于标准化数据的合理假设
"""

import numpy as np
import pandas as pd

def main():
    print("PySR回归公式边际效应分析（解析方法）")
    print("=" * 70)
    print()

    # 回归公式（Fold 5）
    formula = "y = -x2/((x22/x21)*exp(x21)) + exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21) + 337.20972"
    print(f"公式: {formula}")
    print()

    # 变量含义
    variables = {
        'x2': 'Schedule advance days (工期提前数)',
        'x4': 'Bid price (投标价格)',
        'x21': 'Property management fee (去化期间物业管理费)',
        'x22': 'Loan interest rate (贷款利率)'
    }

    print("变量含义:")
    for var, meaning in variables.items():
        print(f"  {var}: {meaning}")
    print()

    # 假设标准化后的数据范围（基于StandardScaler的特性）
    # 99.7%的数据应该在[-3, 3]范围内
    print("标准化数据的合理范围假设（StandardScaler后99.7%在[-3, 3]内）:")
    print()

    # 在几个典型点计算偏导数
    test_points = [
        {'name': '均值点', 'x2': 0, 'x4': 0, 'x21': 0, 'x22': 0},
        {'name': '低值点', 'x2': -1, 'x4': -1, 'x21': -1, 'x22': -1},
        {'name': '高值点', 'x2': 1, 'x4': 1, 'x21': 1, 'x22': 1},
        {'name': '极高值点', 'x2': 2, 'x4': 2, 'x21': 2, 'x22': 2},
    ]

    results = []

    for point in test_points:
        x2, x4, x21, x22 = point['x2'], point['x4'], point['x21'], point['x22']
        name = point['name']

        print(f"{name}: x2={x2}, x4={x4}, x21={x21}, x22={x22}")

        # 计算偏导数（使用解析公式）

        # ∂y/∂x2 = -x21*exp(-x21)/x22
        if abs(x22) > 1e-6:
            dy_dx2 = -x21 * np.exp(-x21) / x22
        else:
            dy_dx2 = np.nan  # 除以0

        # ∂y/∂x4 = -exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21)
        if abs(x21) > 1e-6:
            exponent = -(x4 - 0.3405827) + 4.783752 + 0.7107801 / x21
            dy_dx4 = -np.exp(exponent)
        else:
            dy_dx4 = np.nan  # 除以0

        # ∂y/∂x21: 使用数值微分
        epsilon = 1e-6
        if abs(x21) > 1e-6 and abs(x22) > 1e-6:
            def f(x21_val):
                term1 = -x2 / ((x22 / x21_val) * np.exp(x21_val))
                term2 = np.exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801 / x21_val)
                return term1 + term2 + 337.20972
            dy_dx21 = (f(x21 + epsilon) - f(x21)) / epsilon
        else:
            dy_dx21 = np.nan

        # ∂y/∂x22: 使用数值微分
        if abs(x21) > 1e-6 and abs(x22) > 1e-6:
            def f22(x22_val):
                term1 = -x2 / ((x22_val / x21) * np.exp(x21))
                term2 = np.exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801 / x21)
                return term1 + term2 + 337.20972
            dy_dx22 = (f22(x22 + epsilon) - f22(x22)) / epsilon
        else:
            dy_dx22 = np.nan

        print(f"  dy/dx2  = {dy_dx2 if not np.isnan(dy_dx2) else 'NaN (除以0)'}")
        print(f"  dy/dx4  = {dy_dx4 if not np.isnan(dy_dx4) else 'NaN (除以0)'}")
        print(f"  dy/dx21 = {dy_dx21 if not np.isnan(dy_dx21) else 'NaN'}")
        print(f"  dy/dx22 = {dy_dx22 if not np.isnan(dy_dx22) else 'NaN'}")
        print()

        results.append({
            'point': name,
            'x2': dy_dx2,
            'x4': dy_dx4,
            'x21': dy_dx21,
            'x22': dy_dx22
        })

    print("=" * 70)
    print("关键发现:")
    print("=" * 70)
    print()
    print("1. x2的偏导数在x22=0时无定义（除以0），这解释了为什么样本中会出现异常值")
    print("2. x4的偏导数涉及指数函数，对x21的值非常敏感")
    print("3. 当x21接近0时，多项涉及除以x21的项会导致数值不稳定")
    print("4. 这个公式的边际效应在不同数据点差异巨大，不适合用单一统计量描述")
    print()
    print("=" * 70)
    print("建议:")
    print("=" * 70)
    print()
    print("鉴于公式的复杂性，建议使用以下定性描述代替精确数值:")
    print()
    print("- x22 (贷款利率): 高影响（出现在分母中，小幅变化会引起大幅响应）")
    print("- x4 (投标价格): 高敏感性（出现在指数项中，有指数级放大效应）")
    print("- x21 (物业管理费): 中等到高影响（同时出现在分子、分母和指数中）")
    print("- x2 (工期提前数): 条件性影响（取决于x21和x22的值）")
    print()
    print("或者，直接从简化版的结果中提取:")
    print("- 使用我第一版脚本的输出，但修正x4的计算")
    print("- 或者直接标注为'复杂非线性交互作用，不建议单一数值解释'")

if __name__ == "__main__":
    main()
