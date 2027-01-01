"""
简化版回归边际效应计算
直接计算x2, x4, x21, x22的偏导数
"""

import numpy as np
import pandas as pd
from pathlib import Path

def main():
    # 回归公式（来自Fold 5）
    # y = -x2/((x22/x21)*exp(x21)) + exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21) + 337.20972

    # 读取样本数据
    data_file = Path("data/项目数据收集表v2.0.xlsx")
    df = pd.read_excel(data_file, header=2)

    # 变量映射（根据实际的变量名）
    variable_map = {
        'x2': '工期提前数（天）',
        'x4': '投标价格（万元）',
        'x21': '去化期间物业管理费（万元）',
        'x22': '当期经营贷款年化利率（%）'
    }

    # 提取变量数据（假设列名存在）
    variables_data = {}
    for var_key, var_name in variable_map.items():
        if var_name in df.columns:
            variables_data[var_key] = df[var_name].values
        else:
            print(f"警告：找不到列 {var_name}")
            variables_data[var_key] = np.zeros(len(df))

    n_samples = len(df)
    print(f"样本数：{n_samples}")

    # 计算偏导数
    # 公式：y = -x2/((x22/x21)*exp(x21)) + exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21) + 337.20972

    # 第一项：-x2/((x22/x21)*exp(x21)) = -x2*x21*exp(-x21)/x22
    # ∂/∂x2 = -x21*exp(-x21)/x22
    # ∂/∂x4 = 0
    # ∂/∂x21 = -x2*exp(-x21)/x22 * (1 - x21)  [需要详细计算]
    # ∂/∂x22 = x2*x21*exp(-x21)/x22^2

    # 第二项：exp(-(x4 - 0.3405827) + 4.783752 + 0.7107801/x21)
    # ∂/∂x2 = 0
    # ∂/∂x4 = -exp(...)
    # ∂/∂x21 = -0.7107801/x21^2 * exp(...)
    # ∂/∂x22 = 0

    x2 = variables_data['x2']
    x4 = variables_data['x4']
    x21 = variables_data['x21']
    x22 = variables_data['x22']

    # 计算偏导数（使用数值微分更简单）
    marginal_effects = {}

    # 对每个变量使用数值微分
    epsilon = 1e-6

    for var_name, var_data in [('x2', x2), ('x4', x4), ('x21', x21), ('x22', x22)]:
        effects = []
        for i in range(n_samples):
            # 创建基础参数
            params = {'x2': x2[i], 'x4': x4[i], 'x21': x21[i], 'x22': x22[i]}

            # 计算原函数值
            def f(x2_val, x4_val, x21_val, x22_val):
                term1 = -x2_val / ((x22_val / x21_val) * np.exp(x21_val))
                term2 = np.exp(-(x4_val - 0.3405827) + 4.783752 + 0.7107801 / x21_val)
                return term1 + term2 + 337.20972

            # 数值微分
            params_epsilon = params.copy()
            params_epsilon[var_name] += epsilon
            f_plus = f(params_epsilon['x2'], params_epsilon['x4'],
                      params_epsilon['x21'], params_epsilon['x22'])
            f_base = f(params['x2'], params['x4'], params['x21'], params['x22'])

            derivative = (f_plus - f_base) / epsilon
            effects.append(derivative)

        marginal_effects[var_name] = np.array(effects)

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

    stats_df = pd.DataFrame(stats)

    # 保存结果
    output_dir = Path("results/derivative_analysis")
    output_dir.mkdir(exist_ok=True, parents=True)
    output_file = output_dir / "regression_marginal_effects_new.csv"
    stats_df.to_csv(output_file, index=False, encoding='utf-8-sig')
    print(f"\n新回归边际效应已保存到: {output_file}")
    print("\n统计结果:")
    print(stats_df.to_string(index=False))

if __name__ == "__main__":
    main()
