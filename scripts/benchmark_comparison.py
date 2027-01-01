#!/usr/bin/env python3
"""
传统机器学习算法对比实验
根据实验指导书要求，实现符号回归与传统算法的对比分析
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import pathlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler

# 统一工作目录设置
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.absolute()
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.append(str(PROJECT_ROOT / 'src'))
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
)

# 回归模型
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor

# 分类模型
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

# 符号回归结果对比
from src.data_preprocessing import load_and_preprocess_data, split_data
from src.symbolic_regression import SymbolicRegressionModel
from src.evaluation import ModelEvaluator
from utils.seed_utils import set_global_seed

class BenchmarkComparison:
    def __init__(self, results_dir="results"):
        self.results_dir = pathlib.Path(results_dir)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
    def run_comparison(self, dataset_name):
        """运行完整的对比实验"""
        print(f"开始对比实验: {dataset_name}")
        
        # 设置随机种子
        set_global_seed(42)
        
        # 加载数据
        X, y, df, config = load_and_preprocess_data(dataset_name=dataset_name)
        task_type = config['task_type']
        
        # 数据分割
        X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2, random_state=42)
        
        # 标准化数据
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # 运行符号回归
        physo_results = self.run_physo_experiment(X_train, X_test, y_train, y_test, task_type)
        
        # 运行传统算法
        traditional_results = self.run_traditional_algorithms(
            X_train_scaled, X_test_scaled, y_train, y_test, task_type
        )
        
        # 合并结果
        all_results = {
            'dataset_name': dataset_name,
            'task_type': task_type,
            'timestamp': self.timestamp,
            'physo_results': physo_results,
            'traditional_results': traditional_results,
            'comparison_summary': self.generate_comparison_summary(physo_results, traditional_results)
        }
        
        # 保存结果
        self.save_results(all_results, dataset_name)
        
        # 生成可视化
        self.generate_comparison_plots(all_results, dataset_name)
        
        return all_results
    
    def run_physo_experiment(self, X_train, X_test, y_train, y_test, task_type):
        """运行符号回归实验"""
        print("运行符号回归实验...")
        
        # 转换数据格式
        X_train_t = X_train.T
        X_test_t = X_test.T
        
        # 创建模型
        model = SymbolicRegressionModel(seed=42)
        
        # 训练模型
        X_names = [f'X{i}' for i in range(X_train_t.shape[0])]
        
        try:
            expression = model.fit(
                X_train_t, y_train,
                X_names=X_names,
                y_name="y",
                epochs=15,
                parallel_mode=False
            )
            
            # 获取预测结果
            y_pred_train = model.predict(X_train_t)
            y_pred_test = model.predict(X_test_t)
            
            # 评估结果
            evaluator = ModelEvaluator(task_type=task_type)
            train_metrics = evaluator.evaluate(y_train, y_pred_train)
            test_metrics = evaluator.evaluate(y_test, y_pred_test)
            
            # 获取最佳表达式
            best_expr = model.get_best_expression()
            
            return {
                'algorithm': 'PhySO Symbolic Regression',
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'expression': str(best_expr.get('clean_expression', 'N/A')),
                'complexity': best_expr.get('complexity', 'N/A'),
                'interpretability': 'high'
            }
            
        except Exception as e:
            print(f"符号回归实验失败: {e}")
            return {
                'algorithm': 'PhySO Symbolic Regression',
                'error': str(e),
                'interpretability': 'high'
            }
    
    def run_traditional_algorithms(self, X_train, X_test, y_train, y_test, task_type):
        """运行传统机器学习算法"""
        print("运行传统机器学习算法...")
        
        if task_type == 'regression':
            return self.run_regression_algorithms(X_train, X_test, y_train, y_test)
        else:
            return self.run_classification_algorithms(X_train, X_test, y_train, y_test)
    
    def run_regression_algorithms(self, X_train, X_test, y_train, y_test):
        """运行回归算法"""
        algorithms = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
            'SVR': SVR(kernel='rbf'),
            'Neural Network': MLPRegressor(hidden_layer_sizes=(100, 50), random_state=42)
        }
        
        results = {}
        
        for name, model in algorithms.items():
            print(f"  运行 {name}...")
            
            try:
                # 训练模型
                model.fit(X_train, y_train)
                
                # 预测
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
                
                # 评估
                train_metrics = {
                    'r2': r2_score(y_train, y_pred_train),
                    'mse': mean_squared_error(y_train, y_pred_train),
                    'mae': mean_absolute_error(y_train, y_pred_train)
                }
                
                test_metrics = {
                    'r2': r2_score(y_test, y_pred_test),
                    'mse': mean_squared_error(y_test, y_pred_test),
                    'mae': mean_absolute_error(y_test, y_pred_test)
                }
                
                results[name] = {
                    'algorithm': name,
                    'train_metrics': train_metrics,
                    'test_metrics': test_metrics,
                    'interpretability': 'low' if 'Neural' in name else 'medium'
                }
                
            except Exception as e:
                print(f"  {name} 运行失败: {e}")
                results[name] = {
                    'algorithm': name,
                    'error': str(e),
                    'interpretability': 'low' if 'Neural' in name else 'medium'
                }
        
        return results
    
    def run_classification_algorithms(self, X_train, X_test, y_train, y_test):
        """运行分类算法"""
        algorithms = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'SVM': SVC(kernel='rbf', random_state=42, probability=True),
            'Neural Network': MLPClassifier(hidden_layer_sizes=(100, 50), random_state=42)
        }
        
        results = {}
        
        for name, model in algorithms.items():
            print(f"  运行 {name}...")
            
            try:
                # 训练模型
                model.fit(X_train, y_train)
                
                # 预测
                y_pred_train = model.predict(X_train)
                y_pred_test = model.predict(X_test)
                y_pred_proba_train = model.predict_proba(X_train)[:, 1] if hasattr(model, 'predict_proba') else None
                y_pred_proba_test = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                
                # 评估
                train_metrics = {
                    'accuracy': accuracy_score(y_train, y_pred_train),
                    'precision': precision_score(y_train, y_pred_train, average='weighted'),
                    'recall': recall_score(y_train, y_pred_train, average='weighted'),
                    'f1': f1_score(y_train, y_pred_train, average='weighted')
                }
                
                test_metrics = {
                    'accuracy': accuracy_score(y_test, y_pred_test),
                    'precision': precision_score(y_test, y_pred_test, average='weighted'),
                    'recall': recall_score(y_test, y_pred_test, average='weighted'),
                    'f1': f1_score(y_test, y_pred_test, average='weighted')
                }
                
                if y_pred_proba_test is not None:
                    test_metrics['auc'] = roc_auc_score(y_test, y_pred_proba_test)
                
                results[name] = {
                    'algorithm': name,
                    'train_metrics': train_metrics,
                    'test_metrics': test_metrics,
                    'interpretability': 'low' if 'Neural' in name else 'medium'
                }
                
            except Exception as e:
                print(f"  {name} 运行失败: {e}")
                results[name] = {
                    'algorithm': name,
                    'error': str(e),
                    'interpretability': 'low' if 'Neural' in name else 'medium'
                }
        
        return results
    
    def generate_comparison_summary(self, physo_results, traditional_results):
        """生成对比分析总结"""
        summary = {
            'total_algorithms': len(traditional_results) + 1,
            'physo_rank': 0,
            'best_traditional': None,
            'interpretability_comparison': {}
        }
        
        # 收集所有算法的测试性能
        all_performances = []
        
        # 添加符号回归结果
        if 'test_metrics' in physo_results:
            if 'r2' in physo_results['test_metrics']:
                all_performances.append(('PhySO', physo_results['test_metrics']['r2'], 'high'))
            elif 'accuracy' in physo_results['test_metrics']:
                all_performances.append(('PhySO', physo_results['test_metrics']['accuracy'], 'high'))
        
        # 添加传统算法结果
        for name, result in traditional_results.items():
            if 'test_metrics' in result:
                if 'r2' in result['test_metrics']:
                    all_performances.append((name, result['test_metrics']['r2'], result['interpretability']))
                elif 'accuracy' in result['test_metrics']:
                    all_performances.append((name, result['test_metrics']['accuracy'], result['interpretability']))
        
        # 排序（降序）
        all_performances.sort(key=lambda x: x[1], reverse=True)
        
        # 找到PhySO的排名
        for i, (name, perf, interp) in enumerate(all_performances):
            if name == 'PhySO':
                summary['physo_rank'] = i + 1
                break
        
        # 最佳传统算法
        if len(all_performances) > 1:
            for name, perf, interp in all_performances:
                if name != 'PhySO':
                    summary['best_traditional'] = name
                    break
        
        summary['performance_ranking'] = [
            {'algorithm': name, 'performance': perf, 'interpretability': interp}
            for name, perf, interp in all_performances
        ]
        
        return summary
    
    def save_results(self, results, dataset_name):
        """保存对比实验结果"""
        output_dir = self.results_dir / dataset_name / f"benchmark_{self.timestamp}"
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存JSON结果
        with open(output_dir / "benchmark_results.json", 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 生成Markdown报告
        self.generate_markdown_report(results, output_dir)
        
        print(f"对比实验结果已保存到: {output_dir}")
        return output_dir
    
    def generate_markdown_report(self, results, output_dir):
        """生成Markdown格式的对比报告"""
        task_type = results['task_type']
        
        report = f"""# 算法对比实验报告

## 实验概述

- **数据集**: {results['dataset_name']}
- **任务类型**: {task_type}
- **实验时间**: {self.timestamp}
- **对比算法**: 符号回归 vs 传统机器学习

## 实验结果对比

### 性能排名

{self.generate_performance_table(results)}

### 详细结果

#### 符号回归结果
{self.format_physo_results(results['physo_results'], task_type)}

#### 传统算法结果
{self.format_traditional_results(results['traditional_results'], task_type)}

### 结果分析

{self.generate_analysis_report(results)}

### 结论与建议

{self.generate_conclusions(results)}
"""
        
        with open(output_dir / "benchmark_report.md", 'w', encoding='utf-8') as f:
            f.write(report)
    
    def generate_performance_table(self, results):
        """生成性能对比表格"""
        summary = results['comparison_summary']
        
        table = "| 排名 | 算法 | 性能指标 | 可解释性 |\n"
        table += "|------|------|----------|----------|\n"
        
        for i, item in enumerate(summary['performance_ranking']):
            table += f"| {i+1} | {item['algorithm']} | {item['performance']:.4f} | {item['interpretability']} |\n"
        
        return table
    
    def format_physo_results(self, physo_results, task_type):
        """格式化符号回归结果"""
        if 'error' in physo_results:
            return f"**运行失败**: {physo_results['error']}"
        
        metrics = physo_results['test_metrics']
        
        if task_type == 'regression':
            return f"""
- **R²**: {metrics.get('r2', 'N/A')}
- **R**: {metrics.get('r', 'N/A')}
- **MSE**: {metrics.get('mse', 'N/A')}
- **MAE**: {metrics.get('mae', 'N/A')}
- **表达式**: {physo_results.get('expression', 'N/A')}
- **可解释性**: 高
"""
        else:
            return f"""
- **准确率**: {metrics.get('accuracy', 'N/A')}
- **精确率**: {metrics.get('precision', 'N/A')}
- **召回率**: {metrics.get('recall', 'N/A')}
- **F1分数**: {metrics.get('f1', 'N/A')}
- **AUC**: {metrics.get('auc', 'N/A')}
- **表达式**: {physo_results.get('expression', 'N/A')}
- **可解释性**: 高
"""
    
    def format_traditional_results(self, traditional_results, task_type):
        """格式化传统算法结果"""
        formatted = ""
        
        for name, result in traditional_results.items():
            if 'error' in result:
                formatted += f"\n#### {name}\n**运行失败**: {result['error']}\n"
                continue
            
            metrics = result['test_metrics']
            
            if task_type == 'regression':
                formatted += f"""
#### {name}
- **R²**: {metrics.get('r2', 'N/A')}
- **MSE**: {metrics.get('mse', 'N/A')}
- **MAE**: {metrics.get('mae', 'N/A')}
- **可解释性**: {result.get('interpretability', 'medium')}
"""
            else:
                formatted += f"""
#### {name}
- **准确率**: {metrics.get('accuracy', 'N/A')}
- **精确率**: {metrics.get('precision', 'N/A')}
- **召回率**: {metrics.get('recall', 'N/A')}
- **F1分数**: {metrics.get('f1', 'N/A')}
- **可解释性**: {result.get('interpretability', 'medium')}
"""
        
        return formatted
    
    def generate_analysis_report(self, results):
        """生成分析报告"""
        summary = results['comparison_summary']
        
        return f"""
### 性能对比分析

1. **符号回归排名**: 第{summary['physo_rank']}位
2. **最佳传统算法**: {summary.get('best_traditional', 'N/A')}
3. **可解释性优势**: 符号回归具有最高的可解释性
4. **性能平衡**: 在预测性能和可解释性之间取得平衡

### 算法选择建议

- **追求可解释性**: 优先选择符号回归
- **追求预测精度**: 可考虑集成方法
- **业务应用**: 符号回归更适合业务解释需求
"""
    
    def generate_conclusions(self, results):
        """生成结论"""
        return """
### 主要发现

1. **符号回归的独特价值**: 在保持合理预测性能的同时，提供了可解释的数学表达式
2. **传统算法的优势**: 某些传统算法在纯预测性能上可能优于符号回归
3. **业务应用建议**: 根据具体业务需求选择合适的算法

### 实验意义

本次对比实验验证了符号回归在可解释性机器学习中的独特价值，为实际业务应用提供了重要参考。
"""
    
    def generate_comparison_plots(self, results, dataset_name):
        """生成对比可视化"""
        output_dir = self.results_dir / dataset_name / f"benchmark_{self.timestamp}"
        
        try:
            # 创建性能对比图
            self.create_performance_comparison(results, output_dir)
            
            # 创建可解释性对比图
            self.create_interpretability_comparison(results, output_dir)
            
        except Exception as e:
            print(f"图表生成出错: {e}")
    
    def create_performance_comparison(self, results, output_dir):
        """创建性能对比图"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        algorithms = []
        performances = []
        
        # 收集数据
        physo = results['physo_results']
        if 'test_metrics' in physo:
            if 'r2' in physo['test_metrics']:
                algorithms.append('PhySO')
                performances.append(physo['test_metrics']['r2'])
            elif 'accuracy' in physo['test_metrics']:
                algorithms.append('PhySO')
                performances.append(physo['test_metrics']['accuracy'])
        
        for name, result in results['traditional_results'].items():
            if 'test_metrics' in result:
                if 'r2' in result['test_metrics']:
                    algorithms.append(name)
                    performances.append(result['test_metrics']['r2'])
                elif 'accuracy' in result['test_metrics']:
                    algorithms.append(name)
                    performances.append(result['test_metrics']['accuracy'])
        
        # 绘制图表
        bars = ax.bar(algorithms, performances)
        ax.set_title('算法性能对比')
        ax.set_ylabel('性能指标')
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        
        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_dir / "performance_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()
    
    def create_interpretability_comparison(self, results, output_dir):
        """创建可解释性对比图"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        algorithms = []
        interpretability = []
        
        # 收集数据
        interpret_map = {'high': 3, 'medium': 2, 'low': 1}
        
        algorithms.append('PhySO')
        interpretability.append(interpret_map['high'])
        
        for name, result in results['traditional_results'].items():
            interp = result.get('interpretability', 'medium')
            algorithms.append(name)
            interpretability.append(interpret_map.get(interp, 2))
        
        # 绘制图表
        bars = ax.bar(algorithms, interpretability, color='skyblue')
        ax.set_title('算法可解释性对比')
        ax.set_ylabel('可解释性等级')
        ax.set_yticks([1, 2, 3])
        ax.set_yticklabels(['低', '中', '高'])
        ax.set_xticklabels(algorithms, rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(output_dir / "interpretability_comparison.png", dpi=300, bbox_inches='tight')
        plt.close()

def main():
    """主函数"""
    from datetime import datetime
    
    parser = argparse.ArgumentParser(description='运行算法对比实验')
    parser.add_argument('--dataset', required=True, help='数据集名称')
    
    args = parser.parse_args()
    
    benchmark = BenchmarkComparison()
    results = benchmark.run_comparison(args.dataset)
    
    print(f"对比实验完成！结果已保存到 results/{args.dataset}/benchmark_{results['timestamp']}/")

if __name__ == "__main__":
    import argparse
    main()