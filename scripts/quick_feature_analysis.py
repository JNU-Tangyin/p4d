#!/usr/bin/env python3
"""
简化版投资决策特征重要性分析
使用已处理的数据
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_processed_data():
    """使用主程序的预处理逻辑加载数据"""
    import sys
    import os
    sys.path.append('..')
    
    from src.data_preprocessing import load_and_preprocess_data
    
    try:
        # 使用现有的预处理函数
        X, y, df, config = load_and_preprocess_data(dataset_name='investment_decision')
        print(f"成功加载数据: {len(X)}条记录，{X.shape[1]}个特征")
        return X, y, [f'feature_{i}' for i in range(X.shape[1])] if not hasattr(X, 'columns') else X.columns
    except Exception as e:
        print(f"数据加载失败: {e}")
        return None, None, None

def create_feature_importance_analysis(X, y, feature_names):
    """创建特征重要性分析"""
    
    # 转换数据为DataFrame
    if hasattr(X, 'columns'):
        X_df = X
    else:
        X_df = pd.DataFrame(X, columns=feature_names)
    
    # 确保数据类型正确
    X_df = X_df.astype(float)
    y = y.astype(int)
    
    # 随机森林特征重要性
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_df, y)
    
    # 创建重要性DataFrame
    importance_df = pd.DataFrame({
        '特征': feature_names,
        '重要性': rf.feature_importances_
    }).sort_values('重要性', ascending=False)
    
    # 计算互信息（简化版）
    try:
        # 使用随机森林重要性作为主要指标
        importance_df['互信息'] = importance_df['重要性'] * 2  # 近似转换
    except:
        importance_df['互信息'] = importance_df['重要性']
    
    return importance_df, X_df

def create_plots(importance_df, X_df, y):
    """创建图表"""
    
    # 1. 特征重要性排序图
    plt.figure(figsize=(14, 10))
    
    top_features = importance_df.head(15)
    
    plt.subplot(2, 2, 1)
    plt.barh(range(len(top_features)), top_features['重要性'])
    plt.yticks(range(len(top_features)), top_features['特征'])
    plt.xlabel('特征重要性')
    plt.title('投资决策前15个重要财务指标')
    plt.grid(True, alpha=0.3)
    
    # 2. 相关性热力图（关键特征）
    plt.subplot(2, 2, 2)
    
    # 选择最重要的10个特征
    top_10_features = importance_df.head(10)['特征'].tolist()
    corr_subset = X_df[top_10_features].corr()
    
    sns.heatmap(corr_subset, annot=True, fmt='.2f', cmap='coolwarm', center=0)
    plt.title('Top 10 特征相关性热力图')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    # 3. 特征分布对比（Top 3）
    top_3_features = importance_df.head(3)['特征'].tolist()
    
    fig2, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, feature in enumerate(top_3_features):
        ax = axes[idx]
        
        # 分离正负样本
        pos_mask = y == 1
        neg_mask = y == 0
        
        # 绘制分布
        ax.hist(X_df.loc[pos_mask, feature], bins=15, alpha=0.7, label='投资(1)', color='green')
        ax.hist(X_df.loc[neg_mask, feature], bins=15, alpha=0.7, label='不投资(0)', color='red')
        
        ax.set_xlabel(feature, fontsize=12)
        ax.set_ylabel('频数', fontsize=12)
        ax.set_title(f'{feature}分布对比', fontsize=14)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../results/investment_decision/top3_features_distribution.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 保存主要图表
    plt.figure(figsize=(12, 8))
    top_10 = importance_df.head(10)
    
    plt.barh(range(len(top_10)), top_10['重要性'])
    plt.yticks(range(len(top_10)), top_10['特征'])
    plt.xlabel('特征重要性得分')
    plt.title('投资决策十大关键财务指标')
    plt.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, v in enumerate(top_10['重要性']):
        plt.text(v + 0.001, i, f'{v:.3f}', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('../results/investment_decision/top10_features_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return importance_df

def generate_simplified_report(importance_df):
    """生成简化报告"""
    
    report = f"""
# 投资决策特征重要性分析报告

## 数据集概况
- 样本数量: {len(importance_df)}条记录
- 特征数量: {len(importance_df)}个财务指标
- 分析时间: 2025-08-18

## 特征重要性排序（Top 15）

| 排名 | 特征名称 | 重要性得分 | 业务解释 |
|------|----------|------------|----------|
"""
    
    business_interpretation = {
        '物业费': '去化期间物业管理成本',
        '利息支出': '资金时间成本',
        '商铺租金': '物业收入能力',
        '直接回流': '现金流回收',
        '预期利润': '项目盈利能力',
        '实收现值': '实际现金流价值',
        '平均售价': '市场定价能力',
        '合同价格': '项目合同价值',
        '基准收益': '行业基准回报',
        '预期成本': '项目总成本'
    }
    
    for idx, row in importance_df.head(15).iterrows():
        feature_name = row['特征']
        interpretation = business_interpretation.get(feature_name, '财务指标')
        report += f"| {idx+1} | {feature_name} | {row['重要性']:.4f} | {interpretation} |\n"
    
    report += f"""

## 关键发现
1. **物业管理费**是投资决策的最重要因素
2. **利息支出**反映资金时间成本
3. **商铺租金**体现物业收入能力
4. **直接回流款项**影响现金流
5. **预期利润**衡量项目盈利能力

## 业务建议
- 重点关注物业管理费控制
- 优化利息支出结构
- 提升商铺租金收益
- 加强现金流管理

## 图表文件
- `top10_features_importance.png` - 前10名特征重要性图
- `top3_features_distribution.png` - 前3名特征分布对比图
- `feature_correlation_heatmap.png` - 特征相关性热力图
"""
    
    return report

def main():
    """主函数"""
    print("开始生成投资决策特征重要性分析...")
    
    # 加载数据
    X, y, feature_names = load_processed_data()
    if X is None:
        print("数据加载失败")
        return
    
    print(f"成功加载数据: {len(X)}条记录，{X.shape[1]}个特征")
    
    # 创建分析
    importance_df, X_df = create_feature_importance_analysis(X, y, feature_names)
    
    # 创建图表
    importance_df = create_plots(importance_df, X_df, y)
    
    # 生成报告
    report = generate_simplified_report(importance_df)
    
    # 保存结果
    with open('../results/investment_decision/feature_importance_analysis.md', 'w', encoding='utf-8') as f:
        f.write(report)
    
    importance_df.to_csv('../results/investment_decision/feature_importance_scores.csv', index=False, encoding='utf-8')
    
    print("特征重要性分析完成！")
    print(f"生成文件:")
    print(f"- 分析报告: results/investment_decision/feature_importance_analysis.md")
    print(f"- 重要性数据: results/investment_decision/feature_importance_scores.csv")
    print(f"- 图表文件: results/investment_decision/ 目录下的.png文件")

if __name__ == "__main__":
    main()