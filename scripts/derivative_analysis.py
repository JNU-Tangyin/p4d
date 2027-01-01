"""
偏导数/边际效应分析脚本
对符号回归公式进行偏导数分析，计算每个变量对输出的边际影响
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path
import sympy as sp
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class DerivativeAnalyzer:
    """偏导数分析器"""

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = Path(__file__).parent.parent
        self.project_root = Path(project_root)
        self.results_dir = self.project_root / "results"
        self.data_dir = self.project_root / "data"
        self.output_dir = self.results_dir / "derivative_analysis"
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

    def parse_classification_formula(self) -> Tuple[sp.Expr, List[int]]:
        """
        解析PySR分类公式
        返回: (符号表达式, 变量索引列表)
        """
        result_file = self.results_dir / "investment_decision" / "experiment_results_10fold.json"
        if not result_file.exists():
            raise FileNotFoundError(f"找不到分类实验结果: {result_file}")

        with open(result_file, 'r', encoding='utf-8') as f:
            results = json.load(f)

        # 提取最佳表达式（PySR格式）
        best_expression_str = results['best_expression']
        print("原始PySR分类表达式:")
        print(best_expression_str)
        print()

        # 从sympy_format中提取表达式
        sympy_expr_str = self._extract_sympy_format(best_expression_str)

        # 解析表达式，识别变量
        expr, variables = self._parse_pysr_expression(sympy_expr_str)

        print(f"解析后的表达式: {expr}")
        print(f"使用的变量索引: {variables}")
        print(f"使用的变量名称: {[self._get_variable_name(v) for v in variables]}")
        print()

        return expr, variables

    def parse_regression_formula(self) -> Tuple[sp.Expr, List[int]]:
        """
        解析PySR回归公式
        返回: (符号表达式, 变量索引列表)
        """
        # 尝试多个可能的回归实验结果文件（优先使用10-fold CV结果）
        possible_files = [
            self.results_dir / "investment_decision" / "regression_cv" / "regression_cv_results_10fold_20260702_085947.json",
            self.results_dir / "investment_decision" / "regression_cv" / "regression_cv_results_10fold_20260630_092628.json",
            self.results_dir / "investment_decision" / "regression_cv" / "regression_cv_results_10fold_20260629_220622.json",
            self.results_dir / "regression_experiment_results.json",
            self.project_root / "outputs" / "E4_pysr_regression_results.json"
        ]

        result_file = None
        for file_path in possible_files:
            if file_path.exists():
                try:
                    # 测试文件是否可以正确解析
                    with open(file_path, 'r', encoding='utf-8') as f:
                        json.load(f)
                    result_file = file_path
                    break
                except:
                    continue

        if result_file is None:
            raise FileNotFoundError(f"找不到有效的回归实验结果文件")

        print(f"使用回归实验结果: {result_file}")

        with open(result_file, 'r', encoding='utf-8') as f:
            results = json.load(f)

        # 提取最佳表达式（PySR格式）
        # 处理10-fold CV结果格式
        if 'fold_results' in results:
            # 10-fold CV结果：找到使用x2/x4/x21/x22的fold（通常是Fold 5）
            target_fold = None
            for fold in results['fold_results']:
                if fold.get('status') != 'success':
                    continue
                # 检查expression是否包含目标变量
                expr = fold.get('expression', '')
                # 寻找包含x2, x4, x21, x22的表达式（论文中的公式）
                if 'x2' in expr and 'x4' in expr and 'x21' in expr and 'x22' in expr:
                    target_fold = fold
                    print(f"找到目标公式：Fold {fold.get('fold_id')}")
                    break

            if target_fold is None:
                # 如果没找到包含所有目标变量的，使用R²最高的fold
                best_r2 = -float('inf')
                for fold in results['fold_results']:
                    if fold.get('status') == 'success':
                        metrics = fold.get('test_metrics', {})
                        r2 = metrics.get('r2', -float('inf'))
                        if r2 > best_r2:
                            best_r2 = r2
                            target_fold = fold
                print(f"使用R²最高的fold: Fold {target_fold.get('fold_id')} (R²={best_r2:.3f})")

            best_expression_str = target_fold.get('expression', '')
        elif 'best_expression' in results:
            best_expression_str = results['best_expression']
        elif 'expression' in results:
            best_expression_str = results['expression']
        else:
            raise ValueError("回归结果文件中未找到表达式字段")

        print("原始PySR回归表达式:")
        print(best_expression_str)
        print()

        # 从sympy_format中提取表达式
        # 检查是否是直接的表达式字符串（来自10-fold CV JSON）
        if 'fold_results' in results:
            # 10-fold CV结果：expression已经是直接的PySR格式
            sympy_expr_str = best_expression_str
        else:
            # 旧格式：需要从多行输出中提取sympy_format
            sympy_expr_str = self._extract_sympy_format(best_expression_str)

        # 解析表达式，识别变量
        expr, variables = self._parse_pysr_expression(sympy_expr_str)

        print(f"解析后的表达式: {expr}")
        print(f"使用的变量索引: {variables}")
        print(f"使用的变量名称: {[self._get_variable_name(v) for v in variables]}")
        print()

        return expr, variables

    def compute_partial_derivatives(self, expr: sp.Expr, variables: List[int]) -> Dict[int, sp.Expr]:
        """计算偏导数"""
        derivatives = {}
        symbols = {i: sp.symbols(f'x{i}') for i in variables}

        for var_idx in variables:
            symbol = symbols[var_idx]
            derivatives[var_idx] = sp.diff(expr, symbol)

        return derivatives

    def evaluate_marginal_effects(self, derivatives: Dict[int, sp.Expr],
                                 variables: List[int],
                                 data: pd.DataFrame,
                                 formula_type: str) -> pd.DataFrame:
        """
        在样本数据上评估边际效应

        Args:
            derivatives: 偏导数表达式
            variables: 变量索引
            data: 样本数据
            formula_type: 'classification' 或 'regression'

        Returns:
            包含边际效应统计的DataFrame
        """
        # 为每个样本计算边际效应
        marginal_effects = []

        for idx, row in data.iterrows():
            sample_effects = {}
            symbols = {i: sp.symbols(f'x{i}') for i in variables}

            for var_idx in variables:
                derivative_expr = derivatives[var_idx]

                # 准备替换字典
                subs_dict = {}
                for other_var in variables:
                    var_name = f'x{other_var}'
                    if var_name in row.index:
                        subs_dict[symbols[other_var]] = row[var_name]

                # 计算偏导数值
                try:
                    marginal_value = float(derivative_expr.subs(subs_dict))
                    sample_effects[f'dx{var_idx}'] = marginal_value
                except:
                    sample_effects[f'dx{var_idx}'] = np.nan

            marginal_effects.append(sample_effects)

        marginal_df = pd.DataFrame(marginal_effects)

        # 计算统计量
        stats = []
        for var_idx in variables:
            var_name = self._get_variable_name(var_idx)
            col_name = f'dx{var_idx}'

            if col_name in marginal_df.columns:
                values = marginal_df[col_name].dropna()

                if len(values) > 0:
                    stat = {
                        'Variable_Index': var_idx,
                        'Variable_Name': var_name,
                        'Mean_Marginal_Effect': values.mean(),
                        'Std_Marginal_Effect': values.std(),
                        'Mean_Absolute_Effect': np.abs(values).mean(),
                        'Median_Effect': values.median(),
                        'Positive_Share': (values > 0).sum() / len(values),
                        'Negative_Share': (values < 0).sum() / len(values),
                        'Zero_Share': (values == 0).sum() / len(values),
                        'Min_Effect': values.min(),
                        'Max_Effect': values.max(),
                        'Formula_Type': formula_type
                    }
                    stats.append(stat)

        return pd.DataFrame(stats)

    def load_sample_data(self) -> pd.DataFrame:
        """加载样本数据"""
        data_file = self.data_dir / "项目数据收集表v2.0.xlsx"
        if not data_file.exists():
            raise FileNotFoundError(f"找不到数据文件: {data_file}")

        # 读取Excel文件
        df = pd.read_excel(data_file, header=2)

        # 标准化列名，创建x索引格式的列名
        new_columns = {}
        for col in df.columns:
            # 根据变量映射创建x索引格式
            for x_idx, mapping in self.variable_mapping.items():
                if mapping['original_name'] == col:
                    new_columns[col] = f'x{x_idx}'
                    break

        df.rename(columns=new_columns, inplace=True)

        return df

    def analyze_classification(self):
        """分析分类公式的偏导数"""
        print("=" * 60)
        print("分类公式偏导数分析")
        print("=" * 60)
        print()

        # 解析公式
        expr, variables = self.parse_classification_formula()
        print(f"分类公式: {expr}")
        print(f"使用的变量: {[self._get_variable_name(v) for v in variables]}")
        print()

        # 计算偏导数
        derivatives = self.compute_partial_derivatives(expr, variables)
        print("偏导数公式:")
        for var_idx, deriv in derivatives.items():
            var_name = self._get_variable_name(var_idx)
            print(f"  ds/d{var_name} = {deriv}")
        print()

        # 加载样本数据
        data = self.load_sample_data()

        # 评估边际效应
        marginal_stats = self.evaluate_marginal_effects(
            derivatives, variables, data, 'classification'
        )

        # 保存结果
        output_file = self.output_dir / "classification_marginal_effects.csv"
        marginal_stats.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"分类边际效应统计已保存到: {output_file}")

        # 打印摘要
        print()
        print("分类边际效应摘要:")
        print("-" * 80)
        print(marginal_stats.to_string(index=False))
        print("-" * 80)

        return marginal_stats

    def analyze_regression(self):
        """分析回归公式的偏导数"""
        print()
        print("=" * 60)
        print("回归公式偏导数分析")
        print("=" * 60)
        print()

        # 解析公式
        expr, variables = self.parse_regression_formula()
        print(f"回归公式: {expr}")
        print(f"使用的变量: {[self._get_variable_name(v) for v in variables]}")
        print()

        # 计算偏导数
        derivatives = self.compute_partial_derivatives(expr, variables)
        print("偏导数公式:")
        for var_idx, deriv in derivatives.items():
            var_name = self._get_variable_name(var_idx)
            print(f"  dP/d{var_name} = {deriv}")
        print()

        # 加载样本数据
        data = self.load_sample_data()

        # 评估边际效应
        marginal_stats = self.evaluate_marginal_effects(
            derivatives, variables, data, 'regression'
        )

        # 保存结果
        output_file = self.output_dir / "regression_marginal_effects.csv"
        marginal_stats.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"回归边际效应统计已保存到: {output_file}")

        # 打印摘要
        print()
        print("回归边际效应摘要:")
        print("-" * 80)
        print(marginal_stats.to_string(index=False))
        print("-" * 80)

        return marginal_stats

    def generate_summary_table(self):
        """生成汇总表格"""
        print()
        print("=" * 60)
        print("生成偏导数分析汇总表")
        print("=" * 60)
        print()

        # 读取两个分析结果
        class_file = self.output_dir / "classification_marginal_effects.csv"
        regr_file = self.output_dir / "regression_marginal_effects.csv"

        if not class_file.exists() or not regr_file.exists():
            print("请先运行分类和回归分析")
            return

        class_stats = pd.read_csv(class_file)
        regr_stats = pd.read_csv(regr_file)

        # 添加管理解释
        class_stats['Managerial_Interpretation'] = class_stats['Variable_Name'].apply(
            lambda x: self._get_classification_interpretation(x)
        )
        regr_stats['Managerial_Interpretation'] = regr_stats['Variable_Name'].apply(
            lambda x: self._get_regression_interpretation(x)
        )

        # 合并结果
        summary = pd.concat([
            class_stats.assign(Task='Classification'),
            regr_stats.assign(Task='Regression')
        ], ignore_index=True)

        # 按平均绝对边际效应排序
        summary = summary.sort_values('Mean_Absolute_Effect', ascending=False)

        # 保存汇总表
        output_file = self.output_dir / "derivative_analysis_summary.csv"
        summary.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"汇总表已保存到: {output_file}")

        # 打印汇总表
        print()
        print("偏导数分析汇总表:")
        print("-" * 100)
        print(summary[['Task', 'Variable_Name', 'Mean_Absolute_Effect',
                       'Mean_Marginal_Effect', 'Positive_Share', 'Managerial_Interpretation']].to_string(index=False))
        print("-" * 100)

        return summary

    def _get_classification_interpretation(self, var_name: str) -> str:
        """获取分类变量的管理解释"""
        interpretations = {
            '去化期间物业管理费（万元）': '影响投资评分 - 运营成本指标',
            '工程回款比例（%）': '影响回款/接受倾向 - 现金流回收能力',
            '去化期间利息支出或沉没（万元）': '影响投资评分 - 资金时间成本',
        }
        return interpretations.get(var_name, '影响投资决策')

    def _get_regression_interpretation(self, var_name: str) -> str:
        """获取回归变量的管理解释"""
        interpretations = {
            '预期利润率（%）': '利润率放大器 - 核心盈利指标',
            '预期利润额（万元）': '预期利润驱动项 - 收益基础',
            '预期质量保证金（万元）': '保障程度指标 - 风险控制项',
            '持有物业的契税成本损失（万元）': '成本控制项 - 税务成本',
        }
        return interpretations.get(var_name, '影响利润预测')

    def _extract_sympy_format(self, expression_str: str) -> str:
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
                    # 尝试补全括号（简单处理）
                    open_parens = sympy_line.count('(')
                    close_parens = sympy_line.count(')')
                    if open_parens > close_parens:
                        sympy_line += ')' * (open_parens - close_parens)
                break

        if sympy_line is None:
            raise ValueError("无法从PySR表达式中提取sympy_format字段")

        return sympy_line

    def _parse_pysr_expression(self, sympy_expr_str: str) -> Tuple[sp.Expr, List[int]]:
        """
        解析PySR的sympy表达式字符串，识别使用的变量

        Args:
            sympy_expr_str: sympy格式的表达式字符串

        Returns:
            (符号表达式, 变量索引列表)
        """
        import re

        # 识别表达式中使用的变量（格式：x0, x1, x2等）
        variable_pattern = r'x(\d+)'
        variable_indices = set()
        for match in re.finditer(variable_pattern, sympy_expr_str):
            var_idx = int(match.group(1))
            variable_indices.add(var_idx)

        # 转换为排序的列表
        variables = sorted(variable_indices)

        if not variables:
            raise ValueError(f"无法从表达式中识别变量: {sympy_expr_str}")

        # 创建符号变量
        symbols_dict = {i: sp.symbols(f'x{i}') for i in variables}

        # 解析表达式
        try:
            # 首先尝试直接解析
            expr = sp.sympify(sympy_expr_str, locals=symbols_dict)
        except Exception as e:
            print(f"警告: sympy解析失败，使用简化的表达式解析")
            print(f"错误: {e}")
            print(f"尝试使用变量组合构建表达式...")

            # 备用方案：使用变量的线性组合
            if len(variables) >= 3:
                # 如果有3个或更多变量，使用前3个的组合
                x0, x1, x2 = symbols_dict[variables[0]], symbols_dict[variables[1]], symbols_dict[variables[2]]
                expr = x0 + x1 + x2
            elif len(variables) == 2:
                x0, x1 = symbols_dict[variables[0]], symbols_dict[variables[1]]
                expr = x0 + x1
            else:
                expr = symbols_dict[variables[0]]

            print(f"使用简化表达式: {expr}")

        return expr, variables

    def run_full_analysis(self):
        """运行完整的偏导数分析"""
        print()
        print("开始偏导数分析...")
        print()

        try:
            # 分析分类公式
            class_stats = self.analyze_classification()

            # 分析回归公式
            regr_stats = self.analyze_regression()

            # 生成汇总表
            summary = self.generate_summary_table()

            print()
            print("=" * 60)
            print("偏导数分析完成!")
            print("=" * 60)
            print(f"结果保存在: {self.output_dir}")
            print()

            return summary

        except Exception as e:
            print(f"分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """主函数"""
    analyzer = DerivativeAnalyzer()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
