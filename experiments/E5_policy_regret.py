"""
E5: Policy Regret计算
从各分类模型的混淆矩阵计算决策聚焦指标
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from experiments.common import compute_confusion_matrix


def calculate_policy_regret(tp, tn, fp, fn, w_tp=1.0, w_tn=0.3, w_fp=2.0, w_fn=1.0):
    """
    计算Policy Regret

    Args:
        tp, tn, fp, fn: 混淆矩阵元素
        w_tp, w_tn, w_fp, w_fn: 业务权重

    Returns:
        utility: 效用值
        regret: Policy regret
    """
    utility = w_tp * tp + w_tn * tn - w_fp * fp - w_fn * fn
    return utility


def calculate_oracle_regret(n_positive=58, n_negative=13, w_tp=1.0, w_tn=0.3):
    """
    计算Oracle（完美分类器）的效用

    Args:
        n_positive: 正例数量
        n_negative: 负例数量
        w_tp, w_tn: 业务权重

    Returns:
        oracle_utility: Oracle效用值
    """
    oracle_utility = w_tp * n_positive + w_tn * n_negative
    return oracle_utility


def run_policy_regret_analysis(default_weights=True, sensitivity_analysis=True, augmentation=False):
    """
    运行Policy Regret分析

    Args:
        default_weights: 是否使用默认权重
        sensitivity_analysis: 是否进行权重敏感性分析
        augmentation: 是否使用增强版本的预测结果（默认False）

    Returns:
        regret_df: Policy regret结果DataFrame
        sensitivity_df: 权重敏感性分析DataFrame
    """
    print(f"\n{'='*70}")
    print("E5: Policy Regret Analysis")
    print(f"{'='*70}\n")

    # 1. 从E1收集混淆矩阵
    print("[步骤1] 收集混淆矩阵...")

    # 读取E1的预测结果（根据augmentation参数选择不同版本）
    suffix = '_augmented' if augmentation else ''
    predictions_path = f'outputs/classification_predictions{suffix}.csv'
    if not os.path.exists(predictions_path):
        print(f"[ERROR] 预测文件不存在: {predictions_path}")
        print(f"请先运行E1实验{'（带augmentation）' if augmentation else ''}生成预测结果")
        return None, None

    predictions_df = pd.read_csv(predictions_path)

    # 按模型聚合混淆矩阵
    confusion_matrices = {}
    for model_name in predictions_df['model'].unique():
        model_df = predictions_df[predictions_df['model'] == model_name]

        # 聚合TP, TN, FP, FN
        tp = ((model_df['y_true'] == 1) & (model_df['y_pred'] == 1)).sum()
        tn = ((model_df['y_true'] == 0) & (model_df['y_pred'] == 0)).sum()
        fp = ((model_df['y_true'] == 0) & (model_df['y_pred'] == 1)).sum()
        fn = ((model_df['y_true'] == 1) & (model_df['y_pred'] == 0)).sum()

        confusion_matrices[model_name] = {'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn}
        print(f"  {model_name}: TP={tp}, TN={tn}, FP={fp}, FN={fn}")

    # 2. 从main.py获取传统模型结果（如果需要）
    # 这里可以读取main.py的model_comparison_table_10fold.csv
    traditional_models_path = 'results/investment_decision/model_comparison_table_10fold.csv'
    if os.path.exists(traditional_models_path):
        print("\n[步骤2] 添加传统模型结果...")
        # 这里需要从main.py的结果中提取混淆矩阵
        # 暂时跳过，等E1完成后再处理

    # 3. 计算Policy Regret（默认权重）
    print("\n[步骤3] 计算Policy Regret（默认权重）...")
    w_tp, w_tn, w_fp, w_fn = 1.0, 0.3, 2.0, 1.0

    # 修复：Oracle应该基于单个模型的样本数量计算
    # 先去重预测结果，确保每个样本只计算一次
    predictions_dedup = predictions_df.drop_duplicates(['model', 'sample_id'])

    # 获取单个模型的样本数量作为Oracle基准（使用第一个模型）
    first_model = predictions_dedup['model'].iloc[0]
    single_model_df = predictions_dedup[predictions_dedup['model'] == first_model]

    # 基于单个模型的样本分布计算Oracle
    oracle_test_samples = len(single_model_df)
    oracle_test_pos = single_model_df['y_true'].sum()
    oracle_test_neg = oracle_test_samples - oracle_test_pos

    # 计算基于单个模型样本数的Oracle
    oracle_utility = calculate_oracle_regret(n_positive=oracle_test_pos,
                                           n_negative=oracle_test_neg,
                                           w_tp=w_tp, w_tn=w_tn)

    print(f"  Oracle基准样本数: {oracle_test_samples}个 (正例:{oracle_test_pos}, 负例:{oracle_test_neg})")
    print(f"  Oracle Utility: {oracle_utility:.2f}")

    results = []
    for model_name, cm in confusion_matrices.items():
        tp, tn, fp, fn = cm['tp'], cm['tn'], cm['fp'], cm['fn']

        # 基于去重数据计算Utility
        model_df_dedup = predictions_dedup[predictions_dedup['model'] == model_name]
        if len(model_df_dedup) > 0:
            actual_model_pos = model_df_dedup['y_true'].sum()
            actual_model_neg = len(model_df_dedup) - actual_model_pos

            # 重新计算基于去重数据的混淆矩阵
            model_tp = ((model_df_dedup['y_true'] == 1) & (model_df_dedup['y_pred'] == 1)).sum()
            model_tn = ((model_df_dedup['y_true'] == 0) & (model_df_dedup['y_pred'] == 0)).sum()
            model_fp = ((model_df_dedup['y_true'] == 0) & (model_df_dedup['y_pred'] == 1)).sum()
            model_fn = ((model_df_dedup['y_true'] == 1) & (model_df_dedup['y_pred'] == 0)).sum()

            utility = calculate_policy_regret(model_tp, model_tn, model_fp, model_fn,
                                               w_tp=w_tp, w_tn=w_tn, w_fp=w_fp, w_fn=w_fn)
            regret = oracle_utility - utility

            print(f"  {model_name}: 去重后样本={len(model_df_dedup)}, Utility={utility:.2f}, Regret={regret:.2f}")

            results.append({
                'model': model_name,
                'tp': int(model_tp),
                'tn': int(model_tn),
                'fp': int(model_fp),
                'fn': int(model_fn),
                'utility': utility,
                'policy_regret': regret
            })
        else:
            print(f"  [WARNING] {model_name}: 没有有效预测数据")

    # 添加Oracle行（基于单个模型的样本数）
    results.append({
        'model': 'Oracle',
        'tp': int(oracle_test_pos),
        'tn': int(oracle_test_neg),
        'fp': 0,
        'fn': 0,
        'utility': oracle_utility,
        'policy_regret': 0.0
    })

    print(f"  Oracle: 样本={oracle_test_samples}, Utility={oracle_utility:.2f}, Regret=0.0")

    regret_df = pd.DataFrame(results)

    # 打印结果
    print("\n" + "="*70)
    print("Policy Regret结果（默认权重）")
    print("="*70)
    print(regret_df.to_string(index=False))
    print("="*70)

    # 保存结果
    suffix = '_augmented' if augmentation else ''
    output_path = f'outputs/policy_regret{suffix}.csv'
    regret_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"\n[E5] Policy Regret结果已保存: {output_path}")

    # 4. 权重敏感性分析
    sensitivity_df = None
    if sensitivity_analysis:
        print("\n[步骤4] 权重敏感性分析...")

        # 测试不同FP权重（投资决策中FP代价高）
        fp_weights = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
        base_weights = {'w_tp': 1.0, 'w_tn': 0.3, 'w_fn': 1.0}

        sensitivity_results = []

        for w_fp in fp_weights:
            # 基于单个模型样本数计算Oracle（修复：确保口径一致）
            oracle_utility_sens = calculate_oracle_regret(
                n_positive=oracle_test_pos, n_negative=oracle_test_neg,
                w_tp=base_weights['w_tp'], w_tn=base_weights['w_tn']
            )

            for model_name, cm in confusion_matrices.items():
                # 使用去重后的数据重新计算混淆矩阵
                model_df_dedup = predictions_dedup[predictions_dedup['model'] == model_name]
                if len(model_df_dedup) > 0:
                    tp = ((model_df_dedup['y_true'] == 1) & (model_df_dedup['y_pred'] == 1)).sum()
                    tn = ((model_df_dedup['y_true'] == 0) & (model_df_dedup['y_pred'] == 0)).sum()
                    fp = ((model_df_dedup['y_true'] == 0) & (model_df_dedup['y_pred'] == 1)).sum()
                    fn = ((model_df_dedup['y_true'] == 1) & (model_df_dedup['y_pred'] == 0)).sum()

                    utility = calculate_policy_regret(
                        tp, tn, fp, fn,
                        w_tp=base_weights['w_tp'],
                        w_tn=base_weights['w_tn'],
                        w_fp=w_fp,
                        w_fn=base_weights['w_fn']
                    )
                    regret = oracle_utility_sens - utility
                else:
                    continue

                sensitivity_results.append({
                    'w_fp': w_fp,
                    'model': model_name,
                    'utility': utility,
                    'policy_regret': regret
                })

        sensitivity_df = pd.DataFrame(sensitivity_results)

        # 保存敏感性分析结果
        sensitivity_path = f'outputs/policy_regret_sensitivity{suffix}.csv'
        sensitivity_df.to_csv(sensitivity_path, index=False, encoding='utf-8-sig')
        print(f"[E5] 权重敏感性分析已保存: {sensitivity_path}")

        # 生成可视化
        try:
            plot_sensitivity_analysis(sensitivity_df)
        except Exception as e:
            print(f"[WARNING] 可视化生成失败: {e}")

    return regret_df, sensitivity_df


def plot_sensitivity_analysis(sensitivity_df):
    """
    绘制Policy Regret权重敏感性分析图

    Args:
        sensitivity_df: 敏感性分析数据
    """
    plt.figure(figsize=(10, 6))

    for model_name in sensitivity_df['model'].unique():
        model_data = sensitivity_df[sensitivity_df['model'] == model_name]
        plt.plot(model_data['w_fp'], model_data['policy_regret'],
                marker='o', label=model_name)

    plt.xlabel('FP Weight (w_fp)', fontsize=12)
    plt.ylabel('Policy Regret', fontsize=12)
    plt.title('Policy Regret Sensitivity to FP Weight', fontsize=14)
    plt.legend(loc='upper left')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    output_path = 'figures/Policy_Regret_Sensitivity.png'
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"[E5] 敏感性分析图已保存: {output_path}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description='E5: Policy Regret Analysis')
    parser.add_argument('--no-sensitivity', action='store_true',
                       help='Skip weight sensitivity analysis')
    parser.add_argument('--augmentation', action='store_true',
                       help='Use augmented version of prediction results')

    args = parser.parse_args()

    regret_df, sensitivity_df = run_policy_regret_analysis(
        sensitivity_analysis=not args.no_sensitivity,
        augmentation=args.augmentation
    )

    print("\n[E5] Policy Regret分析完成！")


if __name__ == "__main__":
    main()
