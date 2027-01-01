"""
业务场景试算脚本
演示如何将符号回归预测结果转化为实际管理指标
连接模型预测与投资决策支持
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class BusinessScenarioAnalyzer:
    """业务场景分析器"""

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = Path(__file__).parent.parent
        self.project_root = Path(project_root)
        self.results_dir = self.project_root / "results"
        self.data_dir = self.project_root / "data"
        self.output_dir = self.results_dir / "business_scenarios"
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

    def get_formula_variables(self) -> Tuple[List[int], List[int]]:
        """获取分类和回归公式使用的变量"""
        # 分类公式变量: x12, x13, x15
        class_vars = [12, 13, 15]

        # 回归公式变量: x7, x8, x12, x27
        regr_vars = [7, 8, 12, 27]

        return class_vars, regr_vars

    def evaluate_classification_formula(self, x12: float, x13: float, x15: float) -> float:
        """
        评估分类公式

        公式: sin(exp((-x12 - 0.44074872) * (x13 + x15 + x15 + x13)))
        """
        try:
            value = np.sin(np.exp((-x12 - 0.44074872) * (x13 + x15 + x15 + x13)))
            return value
        except:
            return np.nan

    def evaluate_regression_formula(self, x7: float, x8: float, x12: float, x27: float) -> float:
        """
        评估回归公式

        公式: (x27 + 1.1063285) * (x7 * (x12 * 79.89817 + 117.09104 * x8))
        """
        try:
            value = (x27 + 1.1063285) * (x7 * (x12 * 79.89817 + 117.09104 * x8))
            return value
        except:
            return np.nan

    def calculate_management_indicators(self, TP: float, TC: float, P_SR: float) -> Dict:
        """
        计算管理指标

        Args:
            TP: 合同价格（万元）
            TC: 建设成本（万元）
            P_SR: 符号回归预测利润（万元）

        Returns:
            管理指标字典
        """
        # 可管理成本空间
        Mc = TP - TC - P_SR

        # 盈亏平衡点
        QBE = TC + Mc

        # 利润率
        profit_margin = (P_SR / (TC + 1e-8)) * 100

        # 投资回报率
        roi = (P_SR / (TC + 1e-8)) * 100

        # 风险缓冲
        risk_buffer = Mc / (TP + 1e-8) * 100

        return {
            'Manageable_Cost_Space_Mc': Mc,
            'Break_Even_Point_QBE': QBE,
            'Profit_Margin_Percent': profit_margin,
            'ROI_Percent': roi,
            'Risk_Buffer_Percent': risk_buffer
        }

    def analyze_sample_projects(self, data: pd.DataFrame, n_samples: int = 5) -> pd.DataFrame:
        """分析样本项目"""
        print()
        print("=" * 60)
        print("样本项目业务场景分析")
        print("=" * 60)
        print()

        # 获取公式变量
        class_vars, regr_vars = self.get_formula_variables()

        # 选择代表性样本
        sample_indices = np.random.choice(len(data), min(n_samples, len(data)), replace=False)

        scenario_results = []

        for idx in sample_indices:
            row = data.iloc[idx]

            # 评估分类评分
            x12 = row.get('x12', 0)  # 物业管理费
            x13 = row.get('x13', 0)  # 回款比例
            x15 = row.get('x15', 0)  # 利息支出

            classification_score = self.evaluate_classification_formula(x12, x13, x15)

            # 评估回归预测
            x7 = row.get('x7', 0)    # 利润率
            x8 = row.get('x8', 0)    # 预期利润额
            x12_regr = row.get('x12', 0)  # 质量保证金
            x27 = row.get('x27', 0)  # 契税成本

            P_SR = self.evaluate_regression_formula(x7, x8, x12_regr, x27)

            # 获取基础数据（这些应该是原始数据中的列）
            # 这里使用简化处理，实际应该从原始列获取
            TP = row.get('TP', 5000)  # 示例值，实际应从数据获取
            TC = row.get('TC', 3500)  # 示例值，实际应从数据获取

            # 计算管理指标
            mgmt_indicators = self.calculate_management_indicators(TP, TC, P_SR)

            # 决策建议
            decision = self._make_decision(classification_score, P_SR, mgmt_indicators)

            result = {
                'Project_Index': idx,
                'Classification_Score': classification_score,
                'Predicted_Profit_P_SR': P_SR,
                'Contract_Price_TP': TP,
                'Construction_Cost_TC': TC,
                'Manageable_Cost_Space_Mc': mgmt_indicators['Manageable_Cost_Space_Mc'],
                'Break_Even_Point_QBE': mgmt_indicators['Break_Even_Point_QBE'],
                'Profit_Margin_Percent': mgmt_indicators['Profit_Margin_Percent'],
                'ROI_Percent': mgmt_indicators['ROI_Percent'],
                'Risk_Buffer_Percent': mgmt_indicators['Risk_Buffer_Percent'],
                'Decision': decision['decision'],
                'Action': decision['action'],
                'Risk_Level': decision['risk_level']
            }

            scenario_results.append(result)

        scenarios_df = pd.DataFrame(scenario_results)

        # 保存结果
        output_file = self.output_dir / "sample_project_scenarios.csv"
        scenarios_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"样本项目场景已保存到: {output_file}")

        # 打印结果
        print()
        print("样本项目业务场景:")
        print("-" * 100)
        print(scenarios_df[['Project_Index', 'Classification_Score', 'Predicted_Profit_P_SR',
                            'Manageable_Cost_Space_Mc', 'Decision', 'Action']].to_string(index=False))
        print("-" * 100)

        return scenarios_df

    def _make_decision(self, classification_score: float, predicted_profit: float,
                      mgmt_indicators: Dict) -> Dict:
        """基于预测结果做出决策建议"""
        # 分类阈值
        threshold = 0.5

        # 风险评估
        risk_buffer = mgmt_indicators['Risk_Buffer_Percent']
        profit_margin = mgmt_indicators['Profit_Margin_Percent']

        if classification_score > threshold and predicted_profit > 0:
            if risk_buffer > 20 and profit_margin > 15:
                return {
                    'decision': '强烈推荐投资',
                    'action': '优先审批，快速执行',
                    'risk_level': '低'
                }
            elif risk_buffer > 10 and profit_margin > 10:
                return {
                    'decision': '推荐投资',
                    'action': '标准审批流程',
                    'risk_level': '中低'
                }
            else:
                return {
                    'decision': '谨慎投资',
                    'action': '需要补充风险分析',
                    'risk_level': '中等'
                }
        elif classification_score > 0.3 and classification_score <= threshold:
            return {
                'decision': '需要补充尽调',
                'action': '升级审批流程，要求额外尽职调查',
                'risk_level': '中高'
            }
        else:
            return {
                'decision': '不建议投资',
                'action': '拒绝或要求重大改进',
                'risk_level': '高'
            }

    def create_illustrative_case_studies(self) -> pd.DataFrame:
        """创建说明性案例研究 - 基于真实样本数据"""
        print()
        print("=" * 60)
        print("说明性案例研究（基于真实样本）")
        print("=" * 60)
        print()

        # 加载真实数据
        data = self.load_sample_data()

        # 选择代表性的真实样本作为案例
        # 根据预期利润额排序，选择高、中、低利润的代表性案例
        if '预期利润额（万元）' in data.columns:
            sorted_data = data.sort_values('预期利润额（万元）')

            # 选择高利润项目（前90%分位数）
            high_profit_idx = sorted_data.index[int(len(sorted_data) * 0.9)]
            # 选择中等利润项目（中位数）
            median_profit_idx = sorted_data.index[int(len(sorted_data) * 0.5)]
            # 选择低利润项目（前10%分位数）
            low_profit_idx = sorted_data.index[int(len(sorted_data) * 0.1)]

            case_indices = [high_profit_idx, median_profit_idx, low_profit_idx]
        else:
            # 如果找不到利润列，随机选择3个样本
            case_indices = np.random.choice(len(data), 3, replace=False)

        case_results = []
        case_names = ['案例A：高收益项目', '案例B：中等收益项目', '案例C：谨慎评估项目']

        for i, idx in enumerate(case_indices):
            row = data.iloc[idx]

            # 获取分类变量
            x12 = row.get('x12', 0)  # 物业管理费
            x13 = row.get('x13', 0)  # 回款比例
            x15 = row.get('x15', 0)  # 利息支出

            # 评估分类评分
            classification_score = self.evaluate_classification_formula(x12, x13, x15)

            # 获取回归变量
            x7 = row.get('x7', 0)    # 利润率
            x8 = row.get('x8', 0)    # 预期利润额
            x12_regr = row.get('x12', 0)  # 质量保证金
            x27 = row.get('x27', 0)  # 契税成本

            # 评估回归预测
            P_SR = self.evaluate_regression_formula(x7, x8, x12_regr, x27)

            # 获取基础数据（使用实际数据的真实利润作为基准）
            actual_profit = row.get('预期利润额（万元）', x8)  # 优先使用实际利润

            # 简化处理：假设合同价格和成本基于利润估算
            # 这里使用比例关系，实际应该从原始数据获取
            TC = actual_profit / 0.2  # 假设利润率为20%
            TP = TC * 1.4  # 假设合同价格为成本的1.4倍

            # 计算管理指标
            mgmt_indicators = self.calculate_management_indicators(TP, TC, actual_profit)

            # 决策建议
            decision = self._make_decision(classification_score, actual_profit, mgmt_indicators)

            result = {
                'Case_ID': f'案例{chr(65+i)}',
                'Case_Name': case_names[i],
                'Sample_Index': idx,
                'Description': f'真实样本 #{idx}，实际利润={actual_profit:.2f}万元',
                'Classification_Score': classification_score,
                'Predicted_Profit_P_SR': P_SR,
                'Actual_Profit': actual_profit,
                'Contract_Price_TP': TP,
                'Construction_Cost_TC': TC,
                'Manageable_Cost_Space_Mc': mgmt_indicators['Manageable_Cost_Space_Mc'],
                'Break_Even_Point_QBE': mgmt_indicators['Break_Even_Point_QBE'],
                'Profit_Margin_Percent': mgmt_indicators['Profit_Margin_Percent'],
                'ROI_Percent': mgmt_indicators['ROI_Percent'],
                'Risk_Buffer_Percent': mgmt_indicators['Risk_Buffer_Percent'],
                'Decision': decision['decision'],
                'Action': decision['action'],
                'Risk_Level': decision['risk_level']
            }

            case_results.append(result)

        cases_df = pd.DataFrame(case_results)

        # 保存结果
        output_file = self.output_dir / "illustrative_case_studies.csv"
        cases_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        print(f"案例研究已保存到: {output_file}")

        # 打印结果
        print()
        print("说明性案例研究:")
        print("-" * 100)
        for _, row in cases_df.iterrows():
            print(f"\n{row['Case_ID']}: {row['Case_Name']}")
            print(f"  描述: {row['Description']}")
            print(f"  分类评分: {row['Classification_Score']:.4f}")
            print(f"  实际利润: {row['Actual_Profit']:.2f} 万元")
            print(f"  可管理成本空间: {row['Manageable_Cost_Space_Mc']:.2f} 万元")
            print(f"  决策建议: {row['Decision']}")
            print(f"  行动建议: {row['Action']}")
            print(f"  风险等级: {row['Risk_Level']}")
        print("-" * 100)

        return cases_df

    def generate_decision_framework(self) -> Dict:
        """生成决策框架"""
        print()
        print("=" * 60)
        print("投资决策框架")
        print("=" * 60)
        print()

        framework = {
            'framework_name': '基于符号回归的投资决策双任务框架',
            'version': '1.0',
            'components': {
                'stage_1_classification': {
                    'name': '第一阶段：投资分类筛选',
                    'formula': 's(x) = sin(exp((-x12 - 0.44) × (x13 + 2×x15 + x13)))',
                    'variables': {
                        'x12': '去化期间物业管理费（万元）',
                        'x13': '工程回款比例（%）',
                        'x15': '去化期间利息支出或沉没（万元）'
                    },
                    'threshold': 0.5,
                    'interpretation': {
                        'high_score': '> 0.5：建议进入第二阶段评估',
                        'low_score': '<= 0.5：建议拒绝或要求改进',
                        'borderline': '0.3-0.5：需要补充尽调'
                    }
                },
                'stage_2_regression': {
                    'name': '第二阶段：利润预测和估值',
                    'formula': 'P = (x27 + 1.106) × x7 × (79.898×x12 + 117.091×x8)',
                    'variables': {
                        'x7': '预期利润率（%）',
                        'x8': '预期利润额（万元）',
                        'x12': '预期质量保证金（万元）',
                        'x27': '持有物业的契税成本损失（万元）'
                    },
                    'output': '预期利润额（万元）',
                    'interpretation': {
                        'high_profit': '> 1000万元：优质项目',
                        'moderate_profit': '500-1000万元：良好项目',
                        'low_profit': '< 500万元：需谨慎评估'
                    }
                },
                'stage_3_management': {
                    'name': '第三阶段：管理指标计算',
                    'indicators': {
                        'Mc': '可管理成本空间 = TP - TC - P_SR',
                        'QBE': '盈亏平衡点 = TC + Mc',
                        'profit_margin': '利润率 = P_SR / TC × 100%',
                        'risk_buffer': '风险缓冲 = Mc / TP × 100%'
                    },
                    'decision_criteria': {
                        'low_risk': 'risk_buffer > 20% 且 profit_margin > 15%',
                        'moderate_risk': 'risk_buffer > 10% 且 profit_margin > 10%',
                        'high_risk': '不满足中等风险标准'
                    }
                }
            },
            'workflow': {
                'step1': '计算分类评分 s(x)',
                'step2': '如果 s(x) > 0.5，进入利润预测',
                'step3': '计算预期利润 P_SR',
                'step4': '计算管理指标 (Mc, QBE等)',
                'step5': '基于综合评估做出投资决策'
            }
        }

        # 保存框架
        output_file = self.output_dir / "decision_framework.json"
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(framework, f, ensure_ascii=False, indent=2)

        print("投资决策框架:")
        print(json.dumps(framework, ensure_ascii=False, indent=2))
        print()

        return framework

    def run_full_analysis(self):
        """运行完整的业务场景分析"""
        print()
        print("开始业务场景分析...")
        print()

        try:
            # 加载样本数据
            data = self.load_sample_data()

            # 分析样本项目
            sample_scenarios = self.analyze_sample_projects(data, n_samples=5)

            # 创建案例研究
            case_studies = self.create_illustrative_case_studies()

            # 生成决策框架
            framework = self.generate_decision_framework()

            print()
            print("=" * 60)
            print("业务场景分析完成!")
            print("=" * 60)
            print(f"结果保存在: {self.output_dir}")
            print()

            # 生成总结报告
            self._generate_summary_report()

            return {
                'sample_scenarios': sample_scenarios,
                'case_studies': case_studies,
                'framework': framework
            }

        except Exception as e:
            print(f"分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return None

    def _generate_summary_report(self):
        """生成总结报告"""
        report_file = self.output_dir / "business_scenario_summary.md"

        report_content = """# 业务场景分析总结报告

## 分析框架

本分析基于符号回归的双任务投资决策框架：

### 1. 分类任务：投资决策筛选
- **公式**: s(x) = sin(exp((-x12 - 0.44) × (x13 + 2×x15 + x13)))
- **阈值**: 0.5
- **变量**:
  - x12: 去化期间物业管理费（万元）
  - x13: 工程回款比例（%）
  - x15: 去化期间利息支出或沉没（万元）

### 2. 回归任务：预期利润预测
- **公式**: P = (x27 + 1.106) × x7 × (79.898×x12 + 117.091×x8)
- **变量**:
  - x7: 预期利润率（%）
  - x8: 预期利润额（万元）
  - x12: 预期质量保证金（万元）
  - x27: 持有物业的契税成本损失（万元）

### 3. 管理指标转换
- **可管理成本空间**: Mc = TP - TC - P_SR
- **盈亏平衡点**: QBE = TC + Mc
- **利润率**: profit_margin = P_SR / TC × 100%
- **风险缓冲**: risk_buffer = Mc / TP × 100%

## 主要发现

### 决策流程优化
1. **快速筛选**: 使用分类公式快速评估项目可行性
2. **利润预测**: 对通过筛选的项目进行精确利润预测
3. **管理决策**: 基于预测利润计算管理指标，支持最终决策

### 风险管理
- **边界项目**: 评分在0.3-0.5之间的项目需要补充尽调
- **风险缓冲**: 重点关注可管理成本空间和风险缓冲比例
- **分级决策**: 根据风险等级制定不同的审批流程

### 业务价值
- **决策标准化**: 提供统一的投资决策标准
- **风险量化**: 将定性判断转化为定量分析
- **流程优化**: 明确的决策框架，减少主观判断

## 应用建议

### 项目启动前
1. 使用分类公式进行快速筛选
2. 对候选项目进行利润预测
3. 计算管理指标，评估风险缓冲

### 项目审批中
1. 根据风险等级确定审批流程
2. 对边界项目要求补充尽职调查
3. 使用盈亏平衡分析支持定价决策

### 项目执行中
1. 监控关键变量的变化
2. 动态调整管理指标
3. 及时预警风险变化

## 结论

基于符号回归的投资决策框架为投资管理提供了：
- **科学的决策工具**: 基于数据和公式的客观评估
- **可解释的预测模型**: 明确的公式和变量含义
- **实用的管理指标**: 直接支持业务决策
- **灵活的应用场景**: 适应不同的投资阶段

这个框架实现了从数据到决策的完整闭环，为投资决策提供了科学依据。
"""

        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_content)

        print(f"总结报告已保存到: {report_file}")
        print()


def main():
    """主函数"""
    analyzer = BusinessScenarioAnalyzer()
    analyzer.run_full_analysis()


if __name__ == "__main__":
    main()
