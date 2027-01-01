"""
加州房价数据集改进配置
基于深度分析结果优化符号回归配置
"""

CALIFORNIA_HOUSING_IMPROVED_CONFIG = {
    'dataset_config': {
        'name': '加州房价数据集改进版',
        'target_transform': 'log',  # 对数变换目标变量
        'outlier_handling': 'winsorize',  # 缩尾处理异常值
        'feature_scaling': 'robust',  # 鲁棒标准化
        'feature_selection_threshold': 0.05,  # 降低特征选择阈值
        'interaction_features': True,  # 生成交互特征
    },
    
    'symbolic_regression': {
        'op_names': [
            "add", "sub", "mul", "div", 
            "sqrt", "n2", "inv", "neg",
            "log", "exp", "abs"
        ],  # 移除三角函数，保留经济意义操作符
        'complexity_penalty': 0.001,  # 增加复杂度惩罚
        'max_complexity': 30,  # 限制表达式复杂度
        'population_size': 1000,  # 增加种群大小
        'generations': 100,  # 增加训练代数
    },
    
    'training': {
        'epochs': 50,  # 显著增加训练轮数
        'early_stopping': True,
        'patience': 10,
        'validation_split': 0.2,
    },
    
    'domain_constraints': {
        'positive_only': True,  # 房价必须为正
        'monotonic_income': True,  # 收入越高房价越高
        'spatial_smoothness': True,  # 地理位置平滑变化
    }
}