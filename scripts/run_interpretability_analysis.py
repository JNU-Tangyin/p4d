"""
解释性后处理分析主运行脚本
整合所有分析模块，一键生成完整的解释性分析结果
"""

import sys
from pathlib import Path
import time
import json
from datetime import datetime

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

class InterpretabilityAnalysisPipeline:
    """解释性分析流程"""

    def __init__(self, project_root: str = None):
        if project_root is None:
            project_root = Path(__file__).parent.parent
        self.project_root = Path(project_root)
        self.results_dir = self.project_root / "results"
        self.output_dir = self.results_dir / "interpretability_analysis"
        self.output_dir.mkdir(exist_ok=True, parents=True)

        # 记录开始时间
        self.start_time = time.time()

        # 结果存储
        self.results = {}

    def print_header(self):
        """打印分析头部信息"""
        print()
        print("=" * 80)
        print("符号回归解释性后处理分析")
        print("Symbolic Regression Interpretability Post-Processing Analysis")
        print("=" * 80)
        print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"项目路径: {self.project_root}")
        print(f"输出目录: {self.output_dir}")
        print("=" * 80)
        print()

    def print_footer(self):
        """打印分析尾部信息"""
        end_time = time.time()
        duration = end_time - self.start_time

        print()
        print("=" * 80)
        print("解释性后处理分析完成")
        print("=" * 80)
        print(f"结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"总耗时: {duration:.2f} 秒 ({duration/60:.2f} 分钟)")
        print(f"结果保存在: {self.output_dir}")
        print("=" * 80)
        print()

    def run_derivative_analysis(self):
        """运行偏导数/边际效应分析"""
        print()
        print("模块 1/4: 偏导数/边际效应分析")
        print("-" * 80)

        try:
            from scripts.derivative_analysis import DerivativeAnalyzer

            analyzer = DerivativeAnalyzer(self.project_root)
            result = analyzer.run_full_analysis()

            self.results['derivative_analysis'] = {
                'status': 'success',
                'output_dir': str(analyzer.output_dir),
                'timestamp': datetime.now().isoformat()
            }

            print("[完成] 偏导数分析完成")

        except Exception as e:
            print(f"[失败] 偏导数分析失败: {e}")
            self.results['derivative_analysis'] = {
                'status': 'failed',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def run_sensitivity_analysis(self):
        """运行标准化敏感性分析"""
        print()
        print("模块 2/4: 标准化敏感性分析")
        print("-" * 80)

        try:
            from scripts.sensitivity_analysis import SensitivityAnalyzer

            analyzer = SensitivityAnalyzer(self.project_root)
            result = analyzer.run_full_analysis()

            self.results['sensitivity_analysis'] = {
                'status': 'success',
                'output_dir': str(analyzer.output_dir),
                'timestamp': datetime.now().isoformat()
            }

            print("[完成] 敏感性分析完成")

        except Exception as e:
            print(f"[失败] 敏感性分析失败: {e}")
            self.results['sensitivity_analysis'] = {
                'status': 'failed',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def run_extremum_analysis(self):
        """运行约束极值/阈值分析"""
        print()
        print("模块 3/4: 约束极值/阈值分析")
        print("-" * 80)

        try:
            from scripts.extremum_analysis import ExtremumAnalyzer

            analyzer = ExtremumAnalyzer(self.project_root)
            result = analyzer.run_full_analysis()

            self.results['extremum_analysis'] = {
                'status': 'success',
                'output_dir': str(analyzer.output_dir),
                'timestamp': datetime.now().isoformat()
            }

            print("[完成] 极值分析完成")

        except Exception as e:
            print(f"[失败] 极值分析失败: {e}")
            self.results['extremum_analysis'] = {
                'status': 'failed',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def run_business_scenario_analysis(self):
        """运行业务场景试算分析"""
        print()
        print("模块 4/4: 业务场景试算分析")
        print("-" * 80)

        try:
            # 检查模块是否存在
            from scripts.business_scenario import BusinessScenarioAnalyzer

            analyzer = BusinessScenarioAnalyzer(self.project_root)
            result = analyzer.run_full_analysis()

            self.results['business_scenario'] = {
                'status': 'success',
                'output_dir': str(analyzer.output_dir),
                'timestamp': datetime.now().isoformat()
            }

            print("[完成] 业务场景分析完成")

        except ImportError as e:
            print(f"[跳过] 业务场景分析模块未找到，将跳过此模块")
            self.results['business_scenario'] = {
                'status': 'skipped',
                'error': f'Module not found: {e}',
                'timestamp': datetime.now().isoformat()
            }

        except Exception as e:
            print(f"[失败] 业务场景分析失败: {e}")
            self.results['business_scenario'] = {
                'status': 'failed',
                'error': str(e),
                'timestamp': datetime.now().isoformat()
            }

    def generate_summary_report(self):
        """生成汇总报告"""
        print()
        print("生成汇总报告...")
        print("-" * 80)

        # 统计分析结果
        total_modules = 4
        successful_modules = sum(1 for r in self.results.values() if r.get('status') == 'success')
        failed_modules = total_modules - successful_modules

        # 生成报告
        report = {
            'analysis_title': '符号回归解释性后处理分析汇总报告',
            'analysis_date': datetime.now().isoformat(),
            'project_root': str(self.project_root),
            'summary': {
                'total_modules': total_modules,
                'successful_modules': successful_modules,
                'failed_modules': failed_modules,
                'success_rate': f"{successful_modules/total_modules*100:.1f}%"
            },
            'modules': self.results,
            'output_directories': {
                'derivative_analysis': str(self.results_dir / "derivative_analysis"),
                'sensitivity_analysis': str(self.results_dir / "sensitivity_analysis"),
                'extremum_analysis': str(self.results_dir / "extremum_analysis"),
                'business_scenarios': str(self.results_dir / "business_scenarios"),
                'interpretability_analysis': str(self.output_dir)
            }
        }

        # 保存JSON报告
        json_report_file = self.output_dir / "analysis_summary.json"
        with open(json_report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        # 生成Markdown报告
        md_report_file = self.output_dir / "analysis_summary.md"
        self._generate_markdown_report(report, md_report_file)

        print(f"汇总报告已保存:")
        print(f"  JSON: {json_report_file}")
        print(f"  Markdown: {md_report_file}")

        # 打印摘要
        print()
        print("分析摘要:")
        print(f"  总模块数: {total_modules}")
        print(f"  成功模块: {successful_modules}")
        print(f"  失败模块: {failed_modules}")
        print(f"  成功率: {successful_modules/total_modules*100:.1f}%")

    def _generate_markdown_report(self, report: dict, output_file: Path):
        """生成Markdown格式的报告"""
        md_content = f"""# 符号回归解释性后处理分析汇总报告

## 分析概览

**分析日期**: {report['analysis_date']}
**项目路径**: {report['project_root']}

### 执行摘要

- **总模块数**: {report['summary']['total_modules']}
- **成功模块**: {report['summary']['successful_modules']}
- **失败模块**: {report['summary']['failed_modules']}
- **成功率**: {report['summary']['success_rate']}

## 分析模块详情

### 1. 偏导数/边际效应分析

**目的**: 对符号回归公式求偏导数，计算每个变量对输出的边际影响

**输出文件**:
- `classification_marginal_effects.csv` - 分类公式边际效应统计
- `regression_marginal_effects.csv` - 回归公式边际效应统计
- `derivative_analysis_summary.csv` - 边际效应分析汇总表

**关键指标**:
- 平均边际效应 (Mean Marginal Effect)
- 平均绝对边际效应 (Mean Absolute Effect)
- 正向影响占比 (Positive Share)
- 管理解释 (Managerial Interpretation)

### 2. 标准化敏感性分析

**目的**: 计算变量的标准化敏感性并进行排名，避免传统弹性分析的缺陷

**输出文件**:
- `classification_sensitivity_ranking.csv` - 分类变量敏感性排名
- `regression_sensitivity_ranking.csv` - 回归变量敏感性排名
- `sensitivity_comparison.csv` - 敏感性对比表

**关键指标**:
- 标准化敏感性 (Standardized Sensitivity)
- 方向一致性 (Direction Consistency)
- 稳定性系数 (Stability CV)
- 敏感性等级 (Sensitivity Level)

### 3. 约束极值/阈值分析

**目的**: 在样本变量的可行范围内寻找公式的极值和边界情况

**输出文件**:
- `classification_extremum_analysis.json` - 分类极值分析详情
- `regression_extremum_analysis.json` - 回归极值分析详情
- `classification_extremum_summary.csv` - 分类极值汇总
- `regression_extremum_summary.csv` - 回归极值汇总
- `business_scenarios.csv` - 业务场景配置

**关键场景**:
- 最大投资评分配置
- 最小投资评分配置
- 最大预期利润配置
- 最小预期利润配置
- 边界投资项目

### 4. 业务场景试算分析

**目的**: 演示如何将符号回归预测结果转化为实际管理指标

**输出文件**:
- `sample_project_scenarios.csv` - 样本项目场景分析
- `illustrative_case_studies.csv` - 说明性案例研究
- `decision_framework.json` - 投资决策框架
- `business_scenario_summary.md` - 业务场景分析总结

**管理指标**:
- 可管理成本空间 (Mc = TP - TC - P_SR)
- 盈亏平衡点 (QBE = TC + Mc)
- 利润率 (Profit Margin)
- 投资回报率 (ROI)
- 风险缓冲 (Risk Buffer)

## 输出目录结构

```
results/
├── derivative_analysis/         # 偏导数分析结果
├── sensitivity_analysis/        # 敏感性分析结果
├── extremum_analysis/          # 极值分析结果
├── business_scenarios/         # 业务场景分析结果
└── interpretability_analysis/   # 汇总报告
```

## 使用建议

### 论文撰写
1. **主文表格**: 使用各模块的汇总表
2. **附录详情**: 引用完整的分析结果文件
3. **图表生成**: 基于CSV文件生成可视化图表

### 进一步分析
1. **深度挖掘**: 基于敏感性结果进行特征选择
2. **场景扩展**: 添加更多业务场景案例
3. **动态更新**: 随着新数据加入更新分析结果

## 技术说明

### 分析特点
- **无需重新训练**: 基于已有公式和数据进行后处理
- **数学严谨**: 使用符号计算保证精度
- **业务导向**: 所有分析都关联到具体管理含义
- **可重复性**: 完整的流程记录，可重现结果

### 依赖关系
```
偏导数分析 → 敏感性分析 (依赖偏导数结果)
样本数据 → 极值分析 (使用数据范围)
样本数据 → 场景分析 (演示实际应用)
```

## 结论

本解释性后处理分析为符号回归模型提供了全面的解释性分析，包括：

1. **数学解释**: 通过偏导数理解变量影响机制
2. **相对重要性**: 通过敏感性分析识别关键变量
3. **极值分析**: 理解模型在不同配置下的表现
4. **业务应用**: 将模型输出转化为实际管理工具

这些分析结果直接回应了导师关于"求极值"和"偏导数分析"的要求，为论文增加了重要的解释性分析内容。
"""

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(md_content)

    def run_full_pipeline(self):
        """运行完整分析流程"""
        self.print_header()

        # 依次运行各个分析模块
        self.run_derivative_analysis()
        self.run_sensitivity_analysis()
        self.run_extremum_analysis()
        self.run_business_scenario_analysis()

        # 生成汇总报告
        self.generate_summary_report()

        self.print_footer()

        return self.results


def main():
    """主函数"""
    # 创建分析流程
    pipeline = InterpretabilityAnalysisPipeline()

    # 运行完整流程
    results = pipeline.run_full_pipeline()

    # 返回执行状态
    successful_count = sum(1 for r in results.values() if r.get('status') == 'success')

    if successful_count == 4:
        print("[完成] 所有分析模块成功完成!")
        return 0
    else:
        print(f"[警告] 部分分析模块未完成: {4 - successful_count}/4")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
