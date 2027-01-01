import pandas as pd
import sys
sys.path.insert(0, 'src')
from data_preprocessing import load_and_preprocess_data
from config.datasets_config import DATASETS

# 获取数据集配置
config = DATASETS['investment_decision']

# 读取原始数据
df = pd.read_excel(config['file_path'], header=config['header_row'])
original_columns = list(df.columns)

# 加载处理后的数据
X, y, df_processed, config = load_and_preprocess_data(
    dataset_name='investment_decision',
    task_type='classification',
    do_feature_selection=False
)

# 找出特征选择后保留的列
# 需要追踪哪些列被保留了下来
target_col = config['target_column']

# 排除非特征列
feature_cols = [col for col in original_columns if col not in [
    'Unnamed: 0', 'Unnamed: 1', 'Unnamed: 2', 'Unnamed: 3',  # 前几列
    '项目名称', '地点',  # 可能的标识列
    target_col  # 目标列
]]

# 找出实际使用的特征列
# 通过检查X的列数来推断
print('=== 变量到原始特征的映射 ===')
print(f'X15, X18, X19 对应的原始特征：')
print()

# 加载原始数据看实际列
df_raw = pd.read_excel(config['file_path'], header=config['header_row'])
all_cols = list(df_raw.columns)

# 打印所有可能的特征列（跳过前3个Unnamed和目标列）
feature_cols = [col for col in all_cols if col not in ['Unnamed: 0', 'Unnamed: 1', 'Unnamed: 2', target_col]]

for i in range(len(feature_cols)):
    print(f'X{i:2d}: {feature_cols[i]}')
