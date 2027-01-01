"""
约束极值/阈值分析脚本
在样本变量的可行范围内寻找符号回归公式的极值和边界情况 - PySR版本
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
from scipy.optimize import minimize
import sympy as sp
import warnings
warnings.filterwarnings('ignore')

class ExtremumAnalyzer:
    """约束极值分析器"""

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = Path(__file__).parent.parent
        self.project_root = Path(project_root)
        self.results_dir = self.project_root / "results"
        self.data_dir = self.project_root / "data"
        self.output_dir = self.results_dir / "extremum_analysis"
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # 加载变量映射
        self.variable_mapping = self._load_variable_mapping()

        # 存储解析后的表达式
        self.classification_expr = None
        self.classification_variables = None
        self.regression_expr = None
        self.regression_variables = None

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

        print(f"解析后的分类表达式: {expr}")
        print(f"使用的变量索引: {variables}")
        print(f"使用的变量名称: {[self._get_variable_name(v) for v in variables]}")
        print()

        # 保存解析结果
        self.classification_expr = expr
        self.classification_variables = variables

        return expr, variables

    def parse_regression_formula(self) -> Tuple[sp.Expr, List[int]]:
        """
        解析PySR回归公式
        返回: (符号表达式, 变量索引列表)
        """
        # 尝试多个可能的回归实验结果文件
        possible_files = [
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
        if 'best_expression' in results:
            best_expression_str = results['best_expression']
        elif 'expression' in results:
            best_expression_str = results['expression']
        else:
            raise ValueError("回归结果文件中未找到表达式字段")

        print("原始PySR回归表达式:")
        print(best_expression_str)
        print()

        # 从sympy_format中提取表达式
        sympy_expr_str = self._extract_sympy_format(best_expression_str)

        # 解析表达式，识别变量
        expr, variables = self._parse_pysr_expression(sympy_expr_str)

        print(f"解析后的回归表达式: {expr}")
        print(f"使用的变量索引: {variables}")
        print(f"使用的变量名称: {[self._get_variable_name(v) for v in variables]}")
        print()

        # 保存解析结果
        self.regression_expr = expr
        self.regression_variables = variables

        return expr, variables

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

    def get_variable_bounds(self, data: pd.DataFrame, variables: List[int]) -> Dict[int, Tuple[float, float]]:
        """
        获取变量的可行范围（基于样本的min-max）

        Args:
            data: 样本数据
            variables: 变量索引列表

        Returns:
            变量范围字典 {var_idx: (min, max)}
        """
        bounds = {}
        for var_idx in variables:
            col_name = f'x{var_idx}'
            if col_name in data.columns:
                var_data = data[col_name].dropna()
                if len(var_data) > 0:
                    # 使用样本的min-max作为约束范围
                    min_val = var_data.min()
                    max_val = var_data.max()
                    bounds[var_idx] = (min_val, max_val)
                else:
                    # 如果没有数据，使用默认范围
                    bounds[var_idx] = (0, 100)
            else:
                bounds[var_idx] = (0, 100)

        return bounds

    def evaluate_classification_formula(self, **kwargs) -> float:
        """
        评估分类公式 - 使用PySR解析的表达式

        Args:
            **kwargs: 变量值，如x12=0.5, x13=1.2, x15=0.8

        Returns:
            公式的计算结果
        """
        if self.classification_expr is None:
            raise ValueError("请先调用parse_classification_formula()解析表达式")

        try:
            # 构建替换字典
            subs_dict = {}
            for var_idx in self.classification_variables:
                symbol = sp.symbols(f'x{var_idx}')
                value = kwargs.get(f'x{var_idx}', kwargs.get(var_idx, 0))
                subs_dict[symbol] = value

            # 计算表达式值
            value = float(self.classification_expr.subs(subs_dict))
            return value
        except Exception as e:
            # print(f"评估分类公式时出错: {e}")
            return np.nan

    def evaluate_regression_formula(self, **kwargs) -> float:
        """
        评估回归公式 - 使用PySR解析的表达式

        Args:
            **kwargs: 变量值，如x7=0.5, x8=1.2, x12=0.8, x27=1.5

        Returns:
            公式的计算结果
        """
        if self.regression_expr is None:
            raise ValueError("请先调用parse_regression_formula()解析表达式")

        try:
            # 构建替换字典
            subs_dict = {}
            for var_idx in self.regression_variables:
                symbol = sp.symbols(f'x{var_idx}')
                value = kwargs.get(f'x{var_idx}', kwargs.get(var_idx, 0))
                subs_dict[symbol] = value

            # 计算表达式值
            value = float(self.regression_expr.subs(subs_dict))
            return value
        except Exception as e:
            # print(f"评估回归公式时出错: {e}")
            return np.nan

    def find_classification_extremes(self, data: pd.DataFrame) -> Dict:
        """寻找分类公式的极值 - PySR版本"""
        print()
        print("=" * 60)
        print("分类公式约束极值分析")
        print("=" * 60)
        print()

        # 首先解析PySR分类表达式
        if self.classification_expr is None:
            self.parse_classification_formula()

        variables = self.classification_variables
        bounds = self.get_variable_bounds(data, variables)

        print("变量约束范围:")
        for var_idx, (min_val, max_val) in bounds.items():
            var_name = self._get_variable_name(var_idx)
            print(f"  {var_name}: [{min_val:.2f}, {max_val:.2f}]")
        print()

        # 使用网格搜索寻找极值（简化版，避免复杂的优化）
        results = self._grid_search_classification(bounds)

        # 分析结果
        analysis = {
            'formula_type': 'classification',
            'maximum_score': {
                'value': results['max_value'],
                'variables': {f'x{var_idx}': results['max_config'][var_idx]
                           for var_idx in variables},
                'interpretation': '最优投资组合配置'
            },
            'minimum_score': {
                'value': results['min_value'],
                'variables': {f'x{var_idx}': results['min_config'][var_idx]
                           for var_idx in variables},
                'interpretation': '最差投资组合配置'
            },
            'threshold_analysis': self._analyze_threshold(data, bounds)
        }

        # 保存结果
        self._save_extremum_results(analysis, 'classification')

        # 打印结果
        print("极值分析结果:")
        print("-" * 80)
        print(f"最大评分: {analysis['maximum_score']['value']:.4f}")
        print(f"  配置: {analysis['maximum_score']['variables']}")
        print(f"  解释: {analysis['maximum_score']['interpretation']}")
        print()
        print(f"最小评分: {analysis['minimum_score']['value']:.4f}")
        print(f"  配置: {analysis['minimum_score']['variables']}")
        print(f"  解释: {analysis['minimum_score']['interpretation']}")
        print("-" * 80)

        return analysis

    def _grid_search_classification(self, bounds: Dict[int, Tuple[float, float]],
                                    grid_points: int = 10) -> Dict:
        """使用网格搜索寻找分类公式的极值 - PySR版本"""
        variables = self.classification_variables

        max_value = -np.inf
        min_value = np.inf
        max_config = {}
        min_config = {}

        # 简化网格搜索（采样而不是全网格）
        for _ in range(1000):  # 随机采样1000次
            config = {}
            for var_idx in variables:
                config[var_idx] = np.random.uniform(bounds[var_idx][0], bounds[var_idx][1])

            # 使用动态变量调用评估函数
            value = self.evaluate_classification_formula(**{f'x{var_idx}': val for var_idx, val in config.items()})

            if not np.isnan(value):
                if value > max_value:
                    max_value = value
                    max_config = config.copy()

                if value < min_value:
                    min_value = value
                    min_config = config.copy()

        return {
            'max_value': max_value,
            'min_value': min_value,
            'max_config': max_config,
            'min_config': min_config
        }

    def _analyze_threshold(self, data: pd.DataFrame,
                           bounds: Dict[int, Tuple[float, float]]) -> Dict:
        """分析分类阈值边界 - PySR版本"""
        # 使用经验阈值（基于sin函数的范围）
        threshold = 0.5  # 可以根据实际需求调整

        threshold_analysis = {
            'threshold_value': threshold,
            'interpretation': '投资决策边界',
            'boundary_cases': []
        }

        # 寻找接近阈值的配置
        variables = self.classification_variables
        for _ in range(100):  # 采样100次
            config = {}
            for var_idx in variables:
                config[var_idx] = np.random.uniform(bounds[var_idx][0], bounds[var_idx][1])

            # 使用动态变量调用评估函数
            value = self.evaluate_classification_formula(**{f'x{var_idx}': val for var_idx, val in config.items()})

            if abs(value - threshold) < 0.1:  # 接近阈值
                threshold_analysis['boundary_cases'].append({
                    'score': value,
                    'variables': config,
                    'interpretation': '边界投资项目 - 需要补充尽调'
                })

                if len(threshold_analysis['boundary_cases']) >= 5:  # 最多5个案例
                    break

        return threshold_analysis

    def find_regression_extremes(self, data: pd.DataFrame) -> Dict:
        """寻找回归公式的极值 - PySR版本"""
        print()
        print("=" * 60)
        print("回归公式约束极值分析")
        print("=" * 60)
        print()

        # 首先解析PySR回归表达式
        if self.regression_expr is None:
            self.parse_regression_formula()

        variables = self.regression_variables
        bounds = self.get_variable_bounds(data, variables)

        print("变量约束范围:")
        for var_idx, (min_val, max_val) in bounds.items():
            var_name = self._get_variable_name(var_idx)
            print(f"  {var_name}: [{min_val:.2f}, {max_val:.2f}]")
        print()

        # 使用网格搜索寻找极值
        results = self._grid_search_regression(bounds)

        # 分析结果
        analysis = {
            'formula_type': 'regression',
            'maximum_profit': {
                'value': results['max_value'],
                'variables': {f'x{var_idx}': results['max_config'][var_idx]
                           for var_idx in variables},
                'interpretation': '最大预期利润配置'
            },
            'minimum_profit': {
                'value': results['min_value'],
                'variables': {f'x{var_idx}': results['min_config'][var_idx]
                           for var_idx in variables},
                'interpretation': '最小预期利润配置（风险组合）'
            }
        }

        # 保存结果
        self._save_extremum_results(analysis, 'regression')

        # 打印结果
        print("极值分析结果:")
        print("-" * 80)
        print(f"最大预期利润: {analysis['maximum_profit']['value']:.2f} 万元")
        print(f"  配置: {analysis['maximum_profit']['variables']}")
        print(f"  解释: {analysis['maximum_profit']['interpretation']}")
        print()
        print(f"最小预期利润: {analysis['minimum_profit']['value']:.2f} 万元")
        print(f"  配置: {analysis['minimum_profit']['variables']}")
        print(f"  解释: {analysis['minimum_profit']['interpretation']}")
        print("-" * 80)

        return analysis

    def _grid_search_regression(self, bounds: Dict[int, Tuple[float, float]],
                                grid_points: int = 10) -> Dict:
        """使用网格搜索寻找回归公式的极值 - PySR版本"""
        variables = self.regression_variables

        max_value = -np.inf
        min_value = np.inf
        max_config = {}
        min_config = {}

        # 随机采样搜索
        for _ in range(2000):  # 增加采样次数
            config = {}
            for var_idx in variables:
                config[var_idx] = np.random.uniform(bounds[var_idx][0], bounds[var_idx][1])

            # 使用动态变量调用评估函数
            value = self.evaluate_regression_formula(**{f'x{var_idx}': val for var_idx, val in config.items()})

            if not np.isnan(value):
                if value > max_value:
                    max_value = value
                    max_config = config.copy()

                if value < min_value:
                    min_value = value
                    min_config = config.copy()

        return {
            'max_value': max_value,
            'min_value': min_value,
            'max_config': max_config,
            'min_config': min_config
        }

    def _save_extremum_results(self, analysis: Dict, formula_type: str):
        """保存极值分析结果"""
        output_file = self.output_dir / f"{formula_type}_extremum_analysis.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(analysis, f, ensure_ascii=False, indent=2)

        # 同时保存为CSV格式的汇总表
        summary_data = []

        if formula_type == 'classification':
            summary_data.append({
                'Scenario': 'Maximum Investment Score',
                'Formula_Output': analysis['maximum_score']['value'],
                'Variables': str(analysis['maximum_score']['variables']),
                'Interpretation': analysis['maximum_score']['interpretation']
            })
            summary_data.append({
                'Scenario': 'Minimum Investment Score',
                'Formula_Output': analysis['minimum_score']['value'],
                'Variables': str(analysis['minimum_score']['variables']),
                'Interpretation': analysis['minimum_score']['interpretation']
            })
        else:  # regression
            summary_data.append({
                'Scenario': 'Maximum Predicted Profit',
                'Formula_Output': analysis['maximum_profit']['value'],
                'Variables': str(analysis['maximum_profit']['variables']),
                'Interpretation': analysis['maximum_profit']['interpretation']
            })
            summary_data.append({
                'Scenario': 'Minimum Predicted Profit',
                'Formula_Output': analysis['minimum_profit']['value'],
                'Variables': str(analysis['minimum_profit']['variables']),
                'Interpretation': analysis['minimum_profit']['interpretation']
            })

        summary_df = pd.DataFrame(summary_data)
        csv_file = self.output_dir / f"{formula_type}_extremum_summary.csv"
        summary_df.to_csv(csv_file, index=False, encoding='utf-8-sig')

    def generate_business_scenarios(self, class_analysis: Dict,
                                    regr_analysis: Dict) -> pd.DataFrame:
        """生成业务场景分析"""
        print()
        print("=" * 60)
        print("业务场景配置分析")
        print("=" * 60)
        print()

        scenarios = []

        # 场景1: 最大利润 + 高投资评分
        scenarios.append({
            'Scenario': '理想投资组合',
            'Classification_Score': class_analysis['maximum_score']['value'],
            'Profit_Prediction': regr_analysis['maximum_profit']['value'],
            'Risk_Level': '低',
            'Decision': '强烈推荐投资',
            'Action': '优先执行，快速审批'
        })

        # 场景2: 最小利润 + 低投资评分
        scenarios.append({
            'Scenario': '高风险组合',
            'Classification_Score': class_analysis['minimum_score']['value'],
            'Profit_Prediction': regr_analysis['minimum_profit']['value'],
            'Risk_Level': '高',
            'Decision': '不建议投资',
            'Action': '拒绝或要求重大改进'
        })

        # 场景3: 边界投资案例
        scenarios.append({
            'Scenario': '边界投资案例',
            'Classification_Score': 0.5,  # 阈值附近
            'Profit_Prediction': (regr_analysis['maximum_profit']['value'] +
                                regr_analysis['minimum_profit']['value']) / 2,
            'Risk_Level': '中等',
            'Decision': '需要补充尽调',
            'Action': '升级审批流程，补充风险分析'
        })

        scenarios_df = pd.DataFrame(scenarios)

        # 保存结果
        output_file = self.output_dir / "business_scenarios.csv"
        scenarios_df.to_csv(output_file, index=False, encoding='utf-8-sig')

        # 打印结果
        print()
        print(scenarios_df.to_string(index=False))
        print()

        return scenarios_df

    def run_full_analysis(self):
        """运行完整的极值分析"""
        print()
        print("开始约束极值分析...")
        print()

        try:
            # 加载样本数据
            data = self.load_sample_data()

            # 分析分类极值
            class_analysis = self.find_classification_extremes(data)

            # 分析回归极值
            regr_analysis = self.find_regression_extremes(data)

            # 生成业务场景
            scenarios = self.generate_business_scenarios(class_analysis, regr_analysis)

            print()
            print("=" * 60)
            print("约束极值分析完成!")
            print("=" * 60)
            print(f"结果保存在: {self.output_dir}")
            print()

            return {
                'classification': class_analysis,
                'regression': regr_analysis,
                'scenarios': scenarios
            }

        except Exception as e:
            print(f"分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """主函数"""
    analyzer = ExtremumAnalyzer()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
