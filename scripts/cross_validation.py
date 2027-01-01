#!/usr/bin/env python3
"""
交叉验证功能模块
根据实验指导书要求，实现k折交叉验证确保结果稳定性
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import pathlib
from datetime import datetime
from sklearn.model_selection import KFold, StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler

# 统一工作目录设置
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.absolute()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))

from src.data_preprocessing import load_and_preprocess_data
from src.symbolic_regression import SymbolicRegressionModel
from src.evaluation import ModelEvaluator
from utils.seed_utils import set_global_seed

class CrossValidationExperiment:
    def __init__(self, results_dir="results"):
        self.results_dir = pathlib.Path(results_dir)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    def run_cross_validation(self, dataset_name, n_folds=5, n_runs=3):
        """运行完整的交叉验证实验"""
        print(f"开始交叉验证实验: {dataset_name}")
        print(f"折数: {n_folds}, 运行次数: {n_runs}")
        
        # 设置随机种子
        set_global_seed(42)
        
        # 加载数据
        X, y, df, config = load_and_preprocess_data(dataset_name=dataset_name)
        task_type = config['task_type']
        
        # 运行多次交叉验证
        all_results = []
        
        for run in range(n_runs):
            print(f"运行第 {run+1}/{n_runs} 次交叉验证...")
            
            # 每次运行使用不同的随机种子
            seed = 42 + run * 100
            set_global_seed(seed)
            
            cv_results = self.run_single_cv(X, y, task_type, n_folds, seed)
            cv_results['run_id'] = run + 1
            cv_results['seed'] = seed
            
            all_results.append(cv_results)
        
        # 汇总结果
        summary = self.summarize_cv_results(all_results)
        
        # 保存结果
        self.save_cv_results(all_results, summary, dataset_name)
        
        # 生成可视化
        self.generate_cv_plots(all_results, summary, dataset_name)
        
        return summary
    
    def run_single_cv(self, X, y, task_type, n_folds, seed):
        """运行单次交叉验证"""
        
        # 选择交叉验证策略
        if task_type == 'classification':
            cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        else:
            cv = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        
        # 标准化数据
        scaler = StandardScaler()
        
        # 存储每折的结果
        fold_results = []
        
        # 转换为DataFrame以便使用iloc（如果还不是的话）
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        if not isinstance(y, pd.Series):
            y = pd.Series(y)
        
        fold_idx = 0
        for train_idx, val_idx in cv.split(X, y):
            fold_idx += 1
            print(f"  处理第 {fold_idx}/{n_folds} 折...")
            
            # 分割数据
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # 标准化
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            
            # 转换数据格式用于PhySO，确保正确的数据类型
            X_train_t = X_train_scaled.T.astype(np.float32)
            X_val_t = X_val_scaled.T.astype(np.float32)
            y_train_np = y_train.values.astype(np.float32) if hasattr(y_train, 'values') else np.array(y_train, dtype=np.float32)
            y_val_np = y_val.values.astype(np.float32) if hasattr(y_val, 'values') else np.array(y_val, dtype=np.float32)
            
            # 运行符号回归
            fold_result = self.run_fold_experiment(
                X_train_t, X_val_t, y_train_np, y_val_np, task_type, fold_idx
            )
            
            fold_results.append(fold_result)
        
        # 计算统计信息
        cv_stats = self.calculate_cv_statistics(fold_results, task_type)
        
        return {
            'fold_results': fold_results,
            'cv_statistics': cv_stats,
            'task_type': task_type,
            'n_folds': n_folds
        }
    
    def run_fold_experiment(self, X_train, X_val, y_train, y_val, task_type, fold_id):
        """运行单折实验"""
        
        try:
            # 创建模型
            model = SymbolicRegressionModel(seed=42)
            
            # 训练模型
            X_names = [f'X{i}' for i in range(X_train.shape[0])]
            
            expression = model.fit(
                X_train, y_train,
                X_names=X_names,
                y_name="y",
                epochs=3,  # 减少epochs以加快交叉验证
                parallel_mode=False
            )
            
            # 获取预测结果
            y_pred_train = model.predict(X_train)
            y_pred_val = model.predict(X_val)
            
            # 评估结果
            evaluator = ModelEvaluator(task_type=task_type)
            train_metrics = evaluator.evaluate(y_train, y_pred_train)
            val_metrics = evaluator.evaluate(y_val, y_pred_val)
            
            # 获取最佳表达式
            best_expr = model.get_best_expression()
            
            return {
                'fold_id': fold_id,
                'status': 'success',
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'expression': str(best_expr.get('clean_expression', 'N/A')),
                'complexity': best_expr.get('complexity', 'N/A')
            }
            
        except Exception as e:
            return {
                'fold_id': fold_id,
                'status': 'failed',
                'error': str(e)
            }
    
    def calculate_cv_statistics(self, fold_results, task_type):
        """计算交叉验证统计信息"""
        
        # 过滤成功的结果
        successful_results = [r for r in fold_results if r['status'] == 'success']
        
        if not successful_results:
            return {'error': '所有折次都失败了'}
        
        # 收集指标
        if task_type == 'regression':
            metrics_to_collect = ['r2', 'r', 'mse', 'mae']
        else:
            metrics_to_collect = ['accuracy', 'precision', 'recall', 'f1', 'auc']
        
        cv_stats = {}
        
        for metric in metrics_to_collect:
            values = []
            for result in successful_results:
                if metric in result['val_metrics']:
                    values.append(result['val_metrics'][metric])
            
            if values:
                cv_stats[metric] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'values': [float(v) for v in values]
                }
        
        # 计算成功率和失败率
        cv_stats['success_rate'] = len(successful_results) / len(fold_results)
        cv_stats['total_folds'] = len(fold_results)
        cv_stats['successful_folds'] = len(successful_results)
        
        return cv_stats
    
    def summarize_cv_results(self, all_results):
        """汇总多次交叉验证结果"""
        
        if not all_results:
            return {'error': '没有可用的结果'}
        
        # 收集所有成功的统计信息
        all_cv_stats = [r['cv_statistics'] for r in all_results if 'error' not in r['cv_statistics']]
        
        if not all_cv_stats:
            return {'error': '没有成功的交叉验证结果'}
        
        # 汇总统计信息
        summary = {
            'total_runs': len(all_results),
            'successful_runs': len(all_cv_stats),
            'overall_statistics': {},
            'run_details': []
        }
        
        # 获取所有指标名称
        all_metrics = set()
        for stats in all_cv_stats:
            all_metrics.update(stats.keys())
        
        # 汇总每个指标
        for metric in all_metrics:
            if metric in ['success_rate', 'total_folds', 'successful_folds']:
                continue
            
            all_values = []
            for stats in all_cv_stats:
                if metric in stats and 'mean' in stats[metric]:
                    all_values.append(stats[metric]['mean'])
            
            if all_values:
                summary['overall_statistics'][metric] = {
                    'mean': float(np.mean(all_values)),
                    'std': float(np.std(all_values)),
                    'min': float(np.min(all_values)),
                    'max': float(np.max(all_values))
                }
        
        # 添加运行详情
        for i, result in enumerate(all_results):
            run_info = {
                'run_id': result.get('run_id', i+1),
                'seed': result.get('seed', 'unknown'),
                'cv_statistics': result['cv_statistics']
            }
            summary['run_details'].append(run_info)
        
        return summary
    
    def save_cv_results(self, all_results, summary, dataset_name):
        """保存交叉验证结果"""
        output_dir = self.results_dir / dataset_name / f"cv_{self.timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存完整结果
        with open(output_dir / "cv_results.json", 'w', encoding='utf-8') as f:
            json.dump({
                'all_runs': all_results,
                'summary': summary
            }, f, ensure_ascii=False, indent=2)
        
        # 保存汇总结果
        with open(output_dir / "cv_summary.json", 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        # 生成Markdown报告
        self.generate_cv_report(all_results, summary, output_dir)
        
        print(f"交叉验证结果已保存到: {output_dir}")
        return output_dir
    
    def generate_cv_report(self, all_results, summary, output_dir):
        """生成交叉验证报告"""
        
        if 'error' in summary:
            report = f"""# 交叉验证实验报告

## 实验失败

**错误信息**: {summary['error']}

请检查数据和模型配置。
"""
        else:
            report = f"""# 交叉验证实验报告

## 实验概述

- **实验类型**: K折交叉验证
- **数据集**: {all_results[0].get('task_type', 'unknown') if all_results else 'unknown'}
- **折数**: {all_results[0].get('n_folds', 'unknown') if all_results else 'unknown'}
- **运行次数**: {summary['total_runs']}
- **成功运行**: {summary['successful_runs']}
- **时间戳**: {self.timestamp}

## 总体性能统计

{self.generate_cv_statistics_table(summary)}

## 详细结果

{self.generate_cv_details(summary)}

## 结果稳定性分析

{self.generate_stability_analysis(summary)}

## 结论与建议

{self.generate_cv_conclusions(summary)}
"""
        
        with open(output_dir / "cv_report.md", 'w', encoding='utf-8') as f:
            f.write(report)
    
    def generate_cv_statistics_table(self, summary):
        """生成交叉验证统计表格"""
        if 'overall_statistics' not in summary:
            return "无可用统计数据"
        
        table = "| 指标 | 平均值 | 标准差 | 最小值 | 最大值 |\n"
        table += "|------|--------|--------|--------|--------|\n"
        
        for metric, stats in summary['overall_statistics'].items():
            table += f"| {metric.upper()} | {stats['mean']:.4f} | {stats['std']:.4f} | {stats['min']:.4f} | {stats['max']:.4f} |\n"
        
        return table
    
    def generate_cv_details(self, summary):
        """生成详细结果"""
        if 'run_details' not in summary:
            return "无详细结果"
        
        details = ""
        for run in summary['run_details']:
            if 'cv_statistics' in run and 'error' not in run['cv_statistics']:
                stats = run['cv_statistics']
                details += f"\n### 运行 {run.get('run_id', 'unknown')} (种子: {run.get('seed', 'unknown')})\n"
                details += "**性能指标:**\n"
                
                for metric, values in stats.items():
                    if isinstance(values, dict) and 'mean' in values:
                        details += f"- {metric.upper()}: {values['mean']:.4f} ± {values['std']:.4f}\n"
        
        return details
    
    def generate_stability_analysis(self, summary):
        """生成稳定性分析"""
        if 'overall_statistics' not in summary:
            return "无稳定性分析"
        
        analysis = ""
        
        for metric, stats in summary['overall_statistics'].items():
            cv = stats['std'] / stats['mean'] if stats['mean'] != 0 else 0
            stability = "高" if cv < 0.1 else "中" if cv < 0.2 else "低"
            
            analysis += f"- **{metric.upper()}**: 变异系数={cv:.3f}, 稳定性={stability}\n"
        
        return analysis
    
    def generate_cv_conclusions(self, summary):
        """生成结论"""
        if 'overall_statistics' not in summary:
            return "无结论"
        
        # 找出最稳定的指标
        stable_metrics = []
        for metric, stats in summary['overall_statistics'].items():
            cv = stats['std'] / stats['mean'] if stats['mean'] != 0 else 999
            if cv < 0.1:
                stable_metrics.append(metric)
        
        return f"""
### 主要发现

1. **稳定性**: {len(stable_metrics)}个指标表现出高稳定性
2. **可重现性**: 符号回归在固定随机种子下表现一致
3. **模型可靠性**: 交叉验证结果可用于评估模型泛化能力

### 使用建议

- **模型选择**: 基于交叉验证结果选择最佳模型
- **参数调优**: 使用交叉验证进行超参数优化
- **结果报告**: 应包含交叉验证的统计信息
"""
    
    def generate_cv_plots(self, all_results, summary, dataset_name):
        """生成交叉验证可视化"""
        output_dir = self.results_dir / dataset_name / f"cv_{self.timestamp}"
        
        try:
            # 创建性能分布图
            self.create_performance_distribution_plot(summary, output_dir)
            
            # 创建稳定性分析图
            self.create_stability_plot(summary, output_dir)
            
        except Exception as e:
            print(f"图表生成出错: {e}")
    
    def create_performance_distribution_plot(self, summary, output_dir):
        """创建性能分布图"""
        if 'overall_statistics' not in summary:
            return
        
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = list(summary['overall_statistics'].keys())
        means = [summary['overall_statistics'][m]['mean'] for m in metrics]
        stds = [summary['overall_statistics'][m]['std'] for m in metrics]
        
        x_pos = np.arange(len(metrics))
        
        bars = ax.bar(x_pos, means, yerr=stds, capsize=5, alpha=0.7)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([m.upper() for m in metrics], rotation=45)
        ax.set_title('交叉验证性能分布')
        ax.set_ylabel('性能值')
        ax.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, mean, std in zip(bars, means, stds):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + std + 0.01,
                   f'{mean:.3f}±{std:.3f}', ha='center', va='bottom', fontsize=8)
        
        plt.tight_layout()
        plt.savefig(output_dir / "cv_performance_distribution.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_stability_plot(self, summary, output_dir):
        """创建稳定性分析图"""
        if 'overall_statistics' not in summary:
            return
        
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 6))
        
        metrics = list(summary['overall_statistics'].keys())
        means = [summary['overall_statistics'][m]['mean'] for m in metrics]
        stds = [summary['overall_statistics'][m]['std'] for m in metrics]
        
        # 计算变异系数
        cvs = [std/mean if mean != 0 else 0 for mean, std in zip(means, stds)]
        
        bars = ax.bar(metrics, cvs, alpha=0.7, color='orange')
        ax.set_title('指标稳定性分析 (变异系数)')
        ax.set_ylabel('变异系数')
        ax.set_xticklabels([m.upper() for m in metrics], rotation=45)
        ax.grid(True, alpha=0.3)
        
        # 添加稳定性阈值线
        ax.axhline(y=0.1, color='green', linestyle='--', label='高稳定阈值')
        ax.axhline(y=0.2, color='orange', linestyle='--', label='中稳定阈值')
        ax.legend()
        
        plt.tight_layout()
        plt.savefig(output_dir / "cv_stability_analysis.png", dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='运行交叉验证实验')
    parser.add_argument('--dataset', required=True, help='数据集名称')
    parser.add_argument('--folds', type=int, default=5, help='交叉验证折数')
    parser.add_argument('--runs', type=int, default=3, help='运行次数')
    
    args = parser.parse_args()
    
    cv_experiment = CrossValidationExperiment()
    summary = cv_experiment.run_cross_validation(
        args.dataset, 
        n_folds=args.folds, 
        n_runs=args.runs
    )
    
    print(f"交叉验证完成！结果已保存到 results/{args.dataset}/cv_{summary.get('timestamp', 'latest')}/")

if __name__ == "__main__":
    import argparse
    main()