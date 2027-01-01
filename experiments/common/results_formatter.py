"""
结果格式转换模块 - 处理现有JSON格式到统一CSV格式的转换
"""

import json
import pandas as pd
import numpy as np
import os


def convert_to_unified_csv(json_path, csv_path):
    """
    将现有的JSON格式结果转换为统一CSV格式

    Args:
        json_path: JSON文件路径
        csv_path: 输出CSV文件路径

    Returns:
        success: 是否转换成功
    """
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 提取fold级结果
        fold_results = []
        for fold_result in data.get('all_fold_results', []):
            row = {
                'fold': fold_result.get('global_fold', fold_result.get('fold', 0)),
                'expression': fold_result.get('expression', ''),
            }

            # 添加测试指标
            test_metrics = fold_result.get('test_metrics', {})
            for key, value in test_metrics.items():
                if isinstance(value, (int, float)):
                    row[key] = value
                elif isinstance(value, dict):
                    # 处理嵌套字典（如confusion_matrix）
                    pass

            fold_results.append(row)

        # 转换为DataFrame并保存
        df = pd.DataFrame(fold_results)
        df.to_csv(csv_path, index=False, encoding='utf-8-sig')

        print(f"[ResultsFormatter] 转换完成: {json_path} -> {csv_path}")
        return True

    except Exception as e:
        print(f"[ResultsFormatter] 转换失败: {e}")
        return False


def aggregate_fold_results(csv_path, group_by='method'):
    """
    从fold级结果计算汇总统计（mean±std）

    Args:
        csv_path: CSV文件路径
        group_by: 分组列名 ('method' 或 'seed')

    Returns:
        summary_df: 汇总统计DataFrame
    """
    df = pd.read_csv(csv_path)

    # 获取数值型列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    # 排除非指标列
    exclude_cols = ['fold', 'seed', 'expression']
    metric_cols = [col for col in numeric_cols if col not in exclude_cols]

    if group_by in df.columns:
        # 按指定列分组
        grouped = df.groupby(group_by)[metric_cols].agg(['mean', 'std'])

        # 格式化为mean±std字符串
        formatted = grouped.copy()
        for metric in metric_cols:
            formatted[(metric, 'formatted')] = (
                grouped[(metric, 'mean')].astype(str) + '±' +
                grouped[(metric, 'std')].astype(str)
            )

        return formatted
    else:
        # 直接计算全局统计
        return df[metric_cols].agg(['mean', 'std'])


def format_mean_std(series):
    """
    格式化均值和标准差为 LaTeX 格式

    Args:
        series: 数值序列

    Returns:
        formatted_str: 格式化字符串 (如 "0.85±0.03")
    """
    mean = series.mean()
    std = series.std()
    return f"{mean:.3f}$\\pm${std:.3f}"


def generate_latex_table(csv_path, table_caption="SR Method Comparison"):
    """
    从CSV文件生成LaTeX表格代码

    Args:
        csv_path: CSV文件路径
        table_caption: 表格标题

    Returns:
        latex_code: LaTeX表格代码
    """
    df = pd.read_csv(csv_path)

    if 'method' in df.columns:
        latex_code = "\\begin{table}[htbp]\n"
        latex_code += "\\centering\n"
        latex_code += "\\caption{" + table_caption + "}\n"
        latex_code += "\\begin{tabular}{l|" + "c|" * (len(df.columns)-2) + "c}\n"
        latex_code += "\\hline\n"

        # 表头
        headers = df.columns.tolist()
        latex_code += " & ".join(headers) + " \\\\\n"
        latex_code += "\\hline\n"

        # 数据行
        for _, row in df.iterrows():
            row_data = []
            for col in df.columns:
                if col == 'method':
                    row_data.append(row[col])
                else:
                    # 尝试解析数值
                    try:
                        val = float(row[col])
                        row_data.append(f"{val:.4f}")
                    except:
                        row_data.append(str(row[col]))

            latex_code += " & ".join(row_data) + " \\\\\n"

        latex_code += "\\hline\n"
        latex_code += "\\end{tabular}\n"
        latex_code += "\\end{table}"

        return latex_code
    else:
        return "% Error: 'method' column not found in CSV"
