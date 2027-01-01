"""
正确版本的回归边际效应计算
使用标准化后的数据计算x2, x4, x21, x22的偏导数
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

def main():
    # 回归公式（来自Fold 5）
    # y = -x2/((x22/x21)*exp(x21)) + exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21) + 337.20972
    # 注意：这里的x2, x4, x21, x22都是StandardScaler标准化后的值

    # 读取原始数据
    data_file = Path("data/项目数据收集表v2.0.xlsx")
    df = pd.read_excel(data_file, header=2)

    # 变量映射
    variable_map = {
        'x2': '工期提前数（天）',
        'x4': '投标价格（万元）',
        'x21': '去化期间物业管理费（万元）',
        'x22': '当期经营贷款年化利率（%）'
    }

    # 提取原始变量数据
    raw_data = {}
    for var_key, var_name in variable_map.items():
        if var_name in df.columns:
            raw_data[var_key] = df[var_name].values.astype(float)
        else:
            print(f"警告：找不到列 {var_name}")
            raw_data[var_key] = np.zeros(len(df))

    n_samples = len(df)
    print(f"样本数：{n_samples}")

    # 对每个变量进行StandardScaler标准化
    scaler = StandardScaler()
    normalized_data = {}
    for var_key in ['x2', 'x4', 'x21', 'x22']:
        raw_values = raw_data[var_key].reshape(-1, 1)
        normalized_values = scaler.fit_transform(raw_values).flatten()
        normalized_data[var_key] = normalized_values

    # 使用标准化后的数据计算偏导数
    x2_norm = normalized_data['x2']
    x4_norm = normalized_data['x4']
    x21_norm = normalized_data['x21']
    x22_norm = normalized_data['x22']

    # 公式：y = -x2/((x22/x21)*exp(x21)) + exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21) + 337.20972

    # 计算偏导数（使用解析导数公式）
    marginal_effects = {}

    # ∂y/∂x4 = -exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21)
    # 注意：这里需要处理x21接近0的情况
    derivative_x4 = []
    for i in range(n_samples):
        x21_val = x21_norm[i]
        if abs(x21_val) > 1e-6:  # 避免除以0
            x4_val = x4_norm[i]
            exponent = -(x4_val - 0.3405827) + 4.783752 + 0.7107801 / x21_val
            deriv = -np.exp(exponent)
            derivative_x4.append(deriv)
        else:
            derivative_x4.append(np.nan)
    marginal_effects['x4'] = np.array(derivative_x4)

    # ∂y/∂x2 = -1/((x22/x21)*exp(x21)) = -x21*exp(-x21)/x22
    derivative_x2 = []
    for i in range(n_samples):
        x21_val = x21_norm[i]
        x22_val = x22_norm[i]
        if abs(x22_val) > 1e-6 and abs(x21_val) > 1e-6:
            deriv = -x21_val * np.exp(-x21_val) / x22_val
            derivative_x2.append(deriv)
        else:
            derivative_x2.append(np.nan)
    marginal_effects['x2'] = np.array(derivative_x2)

    # ∂y/∂x22 比较复杂，使用数值微分
    epsilon = 1e-6
    derivative_x22 = []
    for i in range(n_samples):
        if abs(x21_norm[i]) > 1e-6 and abs(x22_norm[i]) > 1e-6:
            def f_x22(x22_val):
                term1 = -x2_norm[i] / ((x22_val / x21_norm[i]) * np.exp(x21_norm[i]))
                term2 = np.exp(-(x4_norm[i] - 0.3405827) + 4.783752 + 0.7107801 / x21_norm[i])
                return term1 + term2 + 337.20972

            f_base = f_x22(x22_norm[i])
            f_plus = f_x22(x22_norm[i] + epsilon)
            deriv = (f_plus - f_base) / epsilon
            derivative_x22.append(deriv)
        else:
            derivative_x22.append(np.nan)
    marginal_effects['x22'] = np.array(derivative_x22)

    # ∂y/∂x21 也使用数值微分
    derivative_x21 = []
    for i in range(n_samples):
        if abs(x21_norm[i]) > 1e-6:
            def f_x21(x21_val):
                term1 = -x2_norm[i] / ((x22_norm[i] / x21_val) * np.exp(x21_val))
                term2 = np.exp(-(x4_norm[i] - 0.3405827) + 4.783752 + 0.7107801 / x21_val)
                return term1 + term2 + 337.20972

            f_base = f_x21(x21_norm[i])
            f_plus = f_x21(x21_norm[i] + epsilon)
            deriv = (f_plus - f_base) / epsilon
            derivative_x21.append(deriv)
        else:
            derivative_x21.append(np.nan)
    marginal_effects['x21'] = np.array(derivative_x21)

    # 计算统计量
    stats = []
    for var_name in ['x2', 'x4', 'x21', 'x22']:
        effects = marginal_effects[var_name]
        effects = effects[np.isfinite(effects)]  # 去除NaN/Inf

        if len(effects) > 0:
            stat = {
                'Variable_Index': var_name,
                'Variable_Name': variable_map[var_name],
                'Mean_Marginal_Effect': effects.mean(),
                'Std_Marginal_Effect': effects.std(),
                'Mean_Absolute_Effect': np.abs(effects).mean(),
                'Median_Effect': np.median(effects),
                'Positive_Share': (effects > 0).sum() / len(effects),
                'Negative_Share': (effects < 0).sum() / len(effects),
                'Zero_Share': (effects == 0).sum() / len(effects),
                'Min_Effect': effects.min(),
                'Max_Effect': effects.max(),
            }
            stats.append(stat)
            print(f"{var_name} ({variable_map[var_name]}):")
            print(f"  均值: {effects.mean():.3f}")
            print(f"  标准差: {effects.std():.3f}")
            print(f"  绝对均值: {np.abs(effects).mean():.3f}")
            print(f"  正效应比例: {(effects > 0).sum() / len(effects):.3f}")
            print(f"  负效应比例: {(effects < 0).sum() / len(effects):.3f}")
            print()

    stats_df = pd.DataFrame(stats)

    # 保存结果
    output_dir = Path("results/derivative_analysis")
    output_dir.mkdir(exist_ok=True, parents=True)
    output_file = output_dir / "regression_marginal_effects_corrected.csv"
    stats_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n修正后的回归边际效应已保存到: {output_file}")

if __name__ == "__main__":
    main()
