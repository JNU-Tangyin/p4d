"""
快速查看回归结果的关键信息
"""

import json
import pandas as pd
from pathlib import Path

def main():
    print("=" * 80)
    print("回归结果文件位置和内容摘要")
    print("=" * 80)
    print()

    # 1. 10-fold CV结果
    cv_file = Path("results/investment_decision/regression_cv/regression_cv_results_10fold_20260702_085947.json")
    if cv_file.exists():
        print("1. 10-fold CV回归结果")
        print(f"   文件: {cv_file}")
        print(f"   大小: {cv_file.stat().st_size / 1024:.1f} KB")

        with open(cv_file, 'r', encoding='utf-8') as f:
            cv_data = json.load(f)

        print(f"   总fold数: {len(cv_data['fold_results'])}")
        print(f"   成功fold数: {sum(1 for f in cv_data['fold_results'] if f['status'] == 'success')}")

        # Fold 5详情
        fold5 = [f for f in cv_data['fold_results'] if f['fold_id'] == 5][0]
        print(f"\n   Fold 5 (论文使用):")
        print(f"     R² = {fold5['test_metrics']['r2']:.3f}")
        print(f"     RMSE = {fold5['test_metrics']['rmse']:.2f}")
        print(f"     表达式: {fold5['expression'][:80]}...")
        print(f"     选择的特征数: {fold5['n_selected_features']}")

        # 平均性能
        successful_folds = [f for f in cv_data['fold_results'] if f['status'] == 'success']
        avg_r2 = sum(f['test_metrics']['r2'] for f in successful_folds) / len(successful_folds)
        std_r2 = (sum((f['test_metrics']['r2'] - avg_r2)**2 for f in successful_folds) / len(successful_folds))**0.5
        print(f"\n   10-fold平均性能:")
        print(f"     R² = {avg_r2:.3f} ± {std_r2:.3f}")
        print()

    # 2. 变量映射
    mapping_file = Path("results/investment_decision/variable_mapping_complete.csv")
    if mapping_file.exists():
        print("2. 变量映射表")
        print(f"   文件: {mapping_file}")

        mapping_df = pd.read_csv(mapping_file, encoding='utf-8-sig')
        print(f"   总变量数: {len(mapping_df)}")

        # 回归公式中的变量
        regression_vars = [2, 4, 21, 22]  # x2, x4, x21, x22
        print(f"\n   回归公式变量映射:")
        for idx in regression_vars:
            if idx < len(mapping_df):
                row = mapping_df.iloc[idx]
                print(f"     x{idx} → {row['Original_Name']}")
        print()

    # 3. 回归对比结果
    comparison_file = Path("results/investment_decision/regression_cv/regression_comparison_table_10fold.csv")
    if comparison_file.exists():
        print("3. 线性模型对比结果")
        print(f"   文件: {comparison_file}")

        comp_df = pd.read_csv(comparison_file, encoding='utf-8-sig')
        print(f"   对比模型数: {len(comp_df)}")
        print("\n   性能对比:")
        print(comp_df.to_string(index=False))
        print()

    # 4. 边际效应
    marginal_file = Path("results/derivative_analysis/regression_marginal_effects_final.csv")
    if marginal_file.exists():
        print("4. 回归边际效应")
        print(f"   文件: {marginal_file}")

        marginal_df = pd.read_csv(marginal_file, encoding='utf-8-sig')
        print(f"   变量数: {len(marginal_df)}")
        print("\n   边际效应摘要:")
        summary_cols = ['Variable_Name', 'Mean_Absolute_Effect', 'Positive_Share', 'Negative_Share']
        print(marginal_df[summary_cols].to_string(index=False))
        print()

    print("=" * 80)
    print("文件位置总结:")
    print("=" * 80)
    print(f"• 10-fold CV结果: {cv_file}")
    print(f"• 变量映射表: {mapping_file}")
    print(f"• 线性模型对比: {comparison_file}")
    print(f"• 边际效应分析: {marginal_file}")

if __name__ == "__main__":
    main()
