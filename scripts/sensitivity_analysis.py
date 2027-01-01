"""
标准化敏感性分析脚本
基于偏导数分析结果，计算变量的标准化敏感性并进行排名
避免传统弹性分析中的单位问题和负值问题
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple
import warnings
warnings.filterwarnings('ignore')

class SensitivityAnalyzer:
    """标准化敏感性分析器"""

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = Path(__file__).parent.parent
        self.project_root = Path(project_root)
        self.results_dir = self.project_root / "results"
        self.data_dir = self.project_root / "data"
        self.output_dir = self.results_dir / "sensitivity_analysis"
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # 加载变量映射
        self.variable_mapping = self._load_variable_mapping()

    def _load_variable_mapping(self) -> Dict:
        """加载变量映射表"""
        mapping_file = self.results_dir / "investment_decision" / "variable_mapping_complete.csv"
        if mapping_file.exists():
            df = pd.read_csv(mapping_file, encoding='utf-8-sig')
            mapping = {}
            for _, row in df.iterrows():
                mapping[row['X_Index']] = {
                    'processed_name': row['Processed_Name'],
                    'original_name': row['Original_Name'],
                    'original_index': row['Original_Index']
                }
            return mapping
        return {}

    def _get_variable_name(self, x_idx: int) -> str:
        """获取变量的业务名称"""
        if x_idx in self.variable_mapping:
            return self.variable_mapping[x_idx]['original_name']
        return f"x{x_idx}"

    def load_derivative_results(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """加载偏导数分析结果"""
        derivative_dir = self.results_dir / "derivative_analysis"

        class_file = derivative_dir / "classification_marginal_effects.csv"
        regr_file = derivative_dir / "regression_marginal_effects.csv"

        if not class_file.exists() or not regr_file.exists():
            raise FileNotFoundError("请先运行偏导数分析脚本 (derivative_analysis.py)")

        class_stats = pd.read_csv(class_file)
        regr_stats = pd.read_csv(regr_file)

        return class_stats, regr_stats

    def load_sample_data(self) -> pd.DataFrame:
        """加载样本数据"""
        data_file = self.data_dir / "项目数据收集表v2.0.xlsx"
        if not data_file.exists():
            raise FileNotFoundError(f"找不到数据文件: {data_file}")

        df = pd.read_excel(data_file, header=2)

        # 标准化列名
        new_columns = {}
        for col in df.columns:
            for x_idx, mapping in self.variable_mapping.items():
                if mapping['original_name'] == col:
                    new_columns[col] = f'x{x_idx}'
                    break

        df.rename(columns=new_columns, inplace=True)

        return df

    def compute_standardized_sensitivity(self, marginal_stats: pd.DataFrame,
                                         data: pd.DataFrame,
                                         formula_type: str) -> pd.DataFrame:
        """
        计算标准化敏感性

        使用标准化敏感性指标，避免弹性分析中的问题：
        S_j = (1/n) * Σ|∂f(x_i)/∂x_j|

        Args:
            marginal_stats: 边际效应统计
            data: 样本数据
            formula_type: 公式类型

        Returns:
            敏感性分析结果
        """
        sensitivity_results = []

        for _, row in marginal_stats.iterrows():
            var_idx = row['Variable_Index']
            var_name = row['Variable_Name']

            # 从边际效应统计中提取
            mean_abs_effect = row['Mean_Absolute_Effect']
            mean_effect = row['Mean_Marginal_Effect']
            positive_share = row['Positive_Share']

            # 计算变异系数（稳定性指标）
            std_effect = row['Std_Marginal_Effect']
            cv = std_effect / (abs(mean_effect) + 1e-8)  # 避免除零

            # 计算影响方向一致性
            direction_consistency = max(positive_share, 1 - positive_share)

            # 敏感性等级
            sensitivity_level = self._classify_sensitivity(mean_abs_effect)

            result = {
                'Variable_Index': var_idx,
                'Variable_Name': var_name,
                'Standardized_Sensitivity': mean_abs_effect,
                'Mean_Direction': mean_effect,
                'Direction_Consistency': direction_consistency,
                'Stability_CV': cv,
                'Positive_Share': positive_share,
                'Sensitivity_Level': sensitivity_level,
                'Formula_Type': formula_type
            }

            sensitivity_results.append(result)

        return pd.DataFrame(sensitivity_results)

    def _classify_sensitivity(self, sensitivity_value: float) -> str:
        """分类敏感性等级"""
        if sensitivity_value > 100:
            return "非常高"
        elif sensitivity_value > 50:
            return "高"
        elif sensitivity_value > 10:
            return "中等"
        elif sensitivity_value > 1:
            return "低"
        else:
            return "非常低"

    def compute_percentile_sensitivity(self, data: pd.DataFrame,
                                       variables: List[int],
                                       formula_type: str) -> pd.DataFrame:
        """
        计算分位数敏感性

        通过变量在25%和75%分位数的变化对输出的影响来评估敏感性

        Args:
            data: 样本数据
            variables: 变量索引列表
            formula_type: 公式类型

        Returns:
            分位数敏感性结果
        """
        percentile_results = []

        for var_idx in variables:
            var_name = self._get_variable_name(var_idx)
            col_name = f'x{var_idx}'

            if col_name not in data.columns:
                continue

            # 获取变量的分位数
            q25 = data[col_name].quantile(0.25)
            q75 = data[col_name].quantile(0.75)
            median = data[col_name].median()

            # 这里简化处理，实际应该根据公式类型计算
            # 由于需要完整的公式计算，这里使用简化版本
            percentile_range = q75 - q25
            percentile_ratio = percentile_range / (abs(median) + 1e-8)

            result = {
                'Variable_Index': var_idx,
                'Variable_Name': var_name,
                'Percentile_Range': percentile_range,
                'Percentile_Ratio': percentile_ratio,
                'Formula_Type': formula_type
            }

            percentile_results.append(result)

        return pd.DataFrame(percentile_results)

    def rank_variables(self, sensitivity_df: pd.DataFrame) -> pd.DataFrame:
        """对变量进行敏感性排名"""
        # 按标准化敏感性排序
        ranked = sensitivity_df.sort_values('Standardized_Sensitivity', ascending=False)

        # 添加排名
        ranked['Rank'] = range(1, len(ranked) + 1)

        # 添加累积贡献
        total_sensitivity = ranked['Standardized_Sensitivity'].sum()
        ranked['Cumulative_Contribution'] = (
            ranked['Standardized_Sensitivity'].cumsum() / total_sensitivity
        )

        return ranked

    def add_interpretation(self, ranked_df: pd.DataFrame,
                          formula_type: str) -> pd.DataFrame:
        """添加管理解释"""
        def get_interpretation(row):
            var_name = row['Variable_Name']
            rank = row['Rank']
            sensitivity = row['Standardized_Sensitivity']

            if formula_type == 'classification':
                base_interpretation = "影响投资决策评分"
                if rank <= 2:
                    level = "关键决策因素"
                elif rank <= 4:
                    level = "重要考虑因素"
                else:
                    level = "一般参考因素"
            else:  # regression
                base_interpretation = "影响预期利润预测"
                if rank <= 2:
                    level = "核心收益驱动"
                elif rank <= 4:
                    level = "重要影响项"
                else:
                    level = "调节性因素"

            return f"{base_interpretation} - {level} (敏感性: {sensitivity:.2f})"

        ranked_df['Interpretation'] = ranked_df.apply(get_interpretation, axis=1)

        return ranked_df

    def generate_comparison_table(self, class_ranked: pd.DataFrame,
                                regr_ranked: pd.DataFrame) -> pd.DataFrame:
        """生成分类和回归的对比表"""
        comparison_data = []

        # 获取Top变量
        top_n = 5

        for _, row in class_ranked.head(top_n).iterrows():
            comparison_data.append({
                'Task': 'Classification',
                'Rank': row['Rank'],
                'Variable': row['Variable_Name'],
                'Sensitivity': row['Standardized_Sensitivity'],
                'Interpretation': row.get('Interpretation', ''),
                'Formula_Type': '分类'
            })

        for _, row in regr_ranked.head(top_n).iterrows():
            comparison_data.append({
                'Task': 'Regression',
                'Rank': row['Rank'],
                'Variable': row['Variable_Name'],
                'Sensitivity': row['Standardized_Sensitivity'],
                'Interpretation': row.get('Interpretation', ''),
                'Formula_Type': '回归'
            })

        comparison_df = pd.DataFrame(comparison_data)

        return comparison_df

    def analyze_classification_sensitivity(self, class_stats: pd.DataFrame,
                                          data: pd.DataFrame) -> pd.DataFrame:
        """分析分类公式的敏感性"""
        print()
        print("=" * 60)
        print("分类公式标准化敏感性分析")
        print("=" * 60)
        print()

        # 计算标准化敏感性
        variables = class_stats['Variable_Index'].tolist()
        sensitivity_df = self.compute_standardized_sensitivity(
            class_stats, data, 'classification'
        )

        # 排名
        ranked_df = self.rank_variables(sensitivity_df)

        # 添加解释
        ranked_df = self.add_interpretation(ranked_df, 'classification')

        # 保存结果
        output_file = self.output_dir / "classification_sensitivity_ranking.csv"
        ranked_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"分类敏感性排名已保存到: {output_file}")

        # 打印摘要
        print()
        print("分类变量敏感性排名:")
        print("-" * 80)
        print(ranked_df[['Rank', 'Variable_Name', 'Standardized_Sensitivity',
                        'Direction_Consistency', 'Interpretation']].to_string(index=False))
        print("-" * 80)

        return ranked_df

    def analyze_regression_sensitivity(self, regr_stats: pd.DataFrame,
                                      data: pd.DataFrame) -> pd.DataFrame:
        """分析回归公式的敏感性"""
        print()
        print("=" * 60)
        print("回归公式标准化敏感性分析")
        print("=" * 60)
        print()

        # 计算标准化敏感性
        variables = regr_stats['Variable_Index'].tolist()
        sensitivity_df = self.compute_standardized_sensitivity(
            regr_stats, data, 'regression'
        )

        # 排名
        ranked_df = self.rank_variables(sensitivity_df)

        # 添加解释
        ranked_df = self.add_interpretation(ranked_df, 'regression')

        # 保存结果
        output_file = self.output_dir / "regression_sensitivity_ranking.csv"
        ranked_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"回归敏感性排名已保存到: {output_file}")

        # 打印摘要
        print()
        print("回归变量敏感性排名:")
        print("-" * 80)
        print(ranked_df[['Rank', 'Variable_Name', 'Standardized_Sensitivity',
                        'Direction_Consistency', 'Interpretation']].to_string(index=False))
        print("-" * 80)

        return ranked_df

    def run_full_analysis(self):
        """运行完整的敏感性分析"""
        print()
        print("开始标准化敏感性分析...")
        print()

        try:
            # 加载偏导数分析结果
            class_stats, regr_stats = self.load_derivative_results()

            # 加载样本数据
            data = self.load_sample_data()

            # 分析分类敏感性
            class_ranked = self.analyze_classification_sensitivity(class_stats, data)

            # 分析回归敏感性
            regr_ranked = self.analyze_regression_sensitivity(regr_stats, data)

            # 生成对比表
            comparison = self.generate_comparison_table(class_ranked, regr_ranked)

            # 保存对比表
            comparison_file = self.output_dir / "sensitivity_comparison.csv"
            comparison.to_csv(comparison_file, index=False, encoding='utf-8-sig')
            print()
            print(f"敏感性对比表已保存到: {comparison_file}")

            # 打印对比表
            print()
            print("=" * 60)
            print("敏感性分析对比汇总")
            print("=" * 60)
            print()
            print(comparison.to_string(index=False))
            print()

            print("=" * 60)
            print("标准化敏感性分析完成!")
            print("=" * 60)
            print(f"结果保存在: {self.output_dir}")
            print()

            # 生成关键发现
            self._generate_key_insights(class_ranked, regr_ranked)

            return comparison

        except Exception as e:
            print(f"分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _generate_key_insights(self, class_ranked: pd.DataFrame,
                              regr_ranked: pd.DataFrame):
        """生成关键发现"""
        print()
        print("=" * 60)
        print("关键发现")
        print("=" * 60)
        print()

        print("分类任务关键变量:")
        top_class = class_ranked.head(3)
        for _, row in top_class.iterrows():
            print(f"  {row['Rank']}. {row['Variable_Name']} - 敏感性: {row['Standardized_Sensitivity']:.2f}")
        print()

        print("回归任务关键变量:")
        top_regr = regr_ranked.head(3)
        for _, row in top_regr.iterrows():
            print(f"  {row['Rank']}. {row['Variable_Name']} - 敏感性: {row['Standardized_Sensitivity']:.2f}")
        print()

        # 识别最重要变量
        top_class_var = class_ranked.iloc[0]['Variable_Name']
        top_regr_var = regr_ranked.iloc[0]['Variable_Name']

        print(f"[发现] 分类最敏感变量: {top_class_var}")
        print(f"[发现] 回归最敏感变量: {top_regr_var}")
        print()


def main():
    """主函数"""
    analyzer = SensitivityAnalyzer()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
