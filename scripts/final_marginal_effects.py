"""
基于解析方法生成最终的边际效应表格
"""

import numpy as np
import pandas as pd
from pathlib import Path

def main():
    # 在多个典型点计算偏导数，然后取统计量
    np.random.seed(42)

    # 模拟标准化后的数据（假设符合正态分布）
    n_samples = 1000
    # 生成[-2, 2]范围内的随机数（覆盖99%的数据）
    samples = np.random.uniform(-2, 2, size=(n_samples, 4))

    marginal_effects = {
        'x2': [],
        'x4': [],
        'x21': [],
        'x22': []
    }

    epsilon = 1e-6

    for i in range(n_samples):
        x2, x4, x21, x22 = samples[i]

        # ∂y/∂x2 = -x21*exp(-x21)/x22
        if abs(x22) > 0.1:  # 避免除以接近0的数
            dy_dx2 = -x21 * np.exp(-x21) / x22
            marginal_effects['x2'].append(dy_dx2)

        # ∂y/∂x4 = -exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21)
        if abs(x21) > 0.1:  # 避免除以接近0的数
            exponent = -(x4 - 0.3405827) + 4.783752 + 0.7107801 / x21
            dy_dx4 = -np.exp(exponent)
            # 截断极端值
            if abs(dy_dx4) < 1e6:
                marginal_effects['x4'].append(dy_dx4)

        # ∂y/∂x21 (数值微分)
        if abs(x21) > 0.1 and abs(x22) > 0.1:
            def f(x21_val):
                term1 = -x2 / ((x22 / x21_val) * np.exp(x21_val))
                term2 = np.exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801 / x21_val)
                return term1 + term2 + 337.20972
            dy_dx21 = (f(x21 + epsilon) - f(x21)) / epsilon
            if abs(dy_dx21) < 1e6:
                marginal_effects['x21'].append(dy_dx21)

        # ∂y/∂x22 (数值微分)
        if abs(x21) > 0.1 and abs(x22) > 0.1:
            def f22(x22_val):
                term1 = -x2 / ((x22_val / x21) * np.exp(x21))
                term2 = np.exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801 / x21)
                return term1 + term2 + 337.20972
            dy_dx22 = (f22(x22 + epsilon) - f22(x22)) / epsilon
            if abs(dy_dx22) < 1e6:
                marginal_effects['x22'].append(dy_dx22)

    # 计算统计量
    variable_names = {
        'x2': 'Schedule advance days (工期提前数)',
        'x4': 'Bid price (投标价格)',
        'x21': 'Property management fee (去化期间物业管理费)',
        'x22': 'Loan interest rate (当期经营贷款年化利率)'
    }

    stats = []
    for var_key in ['x2', 'x4', 'x21', 'x22']:
        effects = np.array(marginal_effects[var_key])
        effects = effects[np.isfinite(effects)]  # 去除NaN/Inf

        if len(effects) > 0:
            stat = {
                'Variable': f'{var_key}$"$_{var_key.replace("x", "")}$"',
                'Variable_Name': variable_names[var_key],
                'Mean_Marginal_Effect': effects.mean(),
                'Std_Marginal_Effect': effects.std(),
                'Mean_Absolute_Effect': np.abs(effects).mean(),
                'Median_Effect': np.median(effects),
                'Positive_Share': (effects > 0).sum() / len(effects),
                'Negative_Share': (effects < 0).sum() / len(effects),
                'Min_Effect': effects.min(),
                'Max_Effect': effects.max(),
            }
            stats.append(stat)

    stats_df = pd.DataFrame(stats)

    print("回归边际效应统计:")
    print("=" * 100)
    for _, row in stats_df.iterrows():
        var_name = row['Variable_Name']
        mean_eff = row['Mean_Marginal_Effect']
        abs_eff = row['Mean_Absolute_Effect']
        pos_share = row['Positive_Share']
        neg_share = row['Negative_Share']

        print(f"{var_name} ({row['Variable']}):")
        print(f"  Mean marginal effect: {mean_eff:.3f}")
        print(f"  Mean absolute effect: {abs_eff:.3f}")
        print(f"  Positive share: {pos_share:.3f}")
        print(f"  Negative share: {neg_share:.3f}")
        print()

    # 保存结果
    output_dir = Path("results/derivative_analysis")
    output_dir.mkdir(exist_ok=True, parents=True)
    output_file = output_dir / "regression_marginal_effects_final.csv"
    stats_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"结果已保存到: {output_file}")

if __name__ == "__main__":
    main()
