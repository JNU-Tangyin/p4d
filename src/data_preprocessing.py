import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
import os
import sys
import pathlib

# 获取项目根目录
PROJECT_ROOT = pathlib.Path(__file__).parent.parent.absolute()
sys.path.append(str(PROJECT_ROOT))

from config.datasets_config import DATASETS, DATASET_ALIASES

# 尝试导入数据增强模块（可选依赖）
try:
    from scripts.gaussian_copula_augmentation import GaussianCopulaDataAugmentation
    AUGMENTATION_AVAILABLE = True
except ImportError:
    AUGMENTATION_AVAILABLE = False
    GaussianCopulaDataAugmentation = None

def DecimalScaler(data):
    """十进制标准化器，带边界保护"""
    # 确保数据在合理范围内
    data = np.array(data, dtype=float)
    max_val = np.max(np.abs(data))
    if max_val == 0:
        max_val = 1.0

    # 使用对数缩放避免极值
    exponent = np.ceil(np.log10(max_val + 1e-10))
    norm_data = data / (10 ** max(exponent, -2))  # 限制最小指数

    # 限制范围在[-1, 1]内
    norm_data = np.clip(norm_data, -1.0, 1.0)
    return norm_data

def DecimalScaler_fit_transform(data):
    """
    十进制标准化器 - fit并transform
    返回标准化后的数据和scaler参数

    Args:
        data: 输入数据 (样本数×特征数)

    Returns:
        norm_data: 标准化后的数据
        max_val: 最大绝对值
        exponent: 计算的指数
    """
    data = np.array(data, dtype=float)
    max_val = np.max(np.abs(data))
    if max_val == 0:
        max_val = 1.0

    exponent = np.ceil(np.log10(max_val + 1e-10))
    norm_data = data / (10 ** max(exponent, -2))
    norm_data = np.clip(norm_data, -1.0, 1.0)

    return norm_data, max_val, exponent

def DecimalScaler_transform(data, max_val, exponent):
    """
    十进制标准化器 - 使用已有参数transform

    Args:
        data: 输入数据 (样本数×特征数)
        max_val: fit时记录的最大绝对值
        exponent: fit时记录的指数

    Returns:
        norm_data: 标准化后的数据
    """
    data = np.array(data, dtype=float)
    norm_data = data / (10 ** max(exponent, -2))
    norm_data = np.clip(norm_data, -1.0, 1.0)
    return norm_data

def MeanScaler(data):
    """均值标准化器，带边界保护"""
    data = np.array(data, dtype=float)
    min_val = np.min(data)
    max_val = np.max(data)
    mean = np.mean(data)
    
    # 防止除零
    range_val = max(max_val - min_val, 1e-8)
    norm_data = (data - mean) / range_val
    
    # 限制范围在[-1, 1]内
    norm_data = np.clip(norm_data, -1.0, 1.0)
    return norm_data

def get_dataset_config(dataset_name):
    """
    获取数据集配置
    
    Args:
        dataset_name: str, 数据集名称或别名
        
    Returns:
        dict, 数据集配置
    """
    # 处理别名
    if dataset_name in DATASET_ALIASES:
        dataset_name = DATASET_ALIASES[dataset_name]
    
    if dataset_name in DATASETS:
        return DATASETS[dataset_name]
    else:
        raise ValueError(f"未知数据集: {dataset_name}")

def load_and_preprocess_data(data_path=None, dataset_name=None, target_column=None, task_type=None, do_feature_selection=False, apply_scaling=True, augmentation=False, return_groups=False):
    """
    加载并预处理数据

    Args:
        data_path: str, 数据文件路径（可选）
        dataset_name: str, 数据集名称（可选）
        target_column: str, 目标变量列名（可选）
        task_type: str, 任务类型（可选）
        do_feature_selection: bool, 是否进行特征选择
        apply_scaling: bool, 是否应用DecimalScaler标准化（默认True）
        augmentation: bool, 是否启用数据增强（仅分类任务有效，默认关闭）
        return_groups: bool, 是否返回group标签（用于GroupKFold，默认关闭）

    Returns:
        X: 预处理后的特征数据（如果apply_scaling=False，则为未标准化的原始数据）
        y: 目标变量
        df: 原始数据DataFrame
        config: 数据集配置
        groups: (可选) group标签数组，用于GroupKFold，确保同一原始项目的增强样本不被分到不同fold
    """
    # 如果提供了数据集名称，使用配置（但不覆盖传入的参数）
    if dataset_name:
        config = get_dataset_config(dataset_name)
        data_path = config['file_path']
        # 只有在未传入target_column和task_type时，才从配置中读取
        if target_column is None:
            target_column = config['target_column']
        if task_type is None:
            task_type = config['task_type']
    elif not data_path:
        # 默认使用投资决策数据集
        config = get_dataset_config('investment_decision')
        data_path = config['file_path']
        if target_column is None:
            target_column = config['target_column']
        if task_type is None:
            task_type = config['task_type']
    else:
        # 如果提供了data_path但没有dataset_name，需要创建一个空config
        config = {}
    
    # 加载数据
    data_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), data_path)
    
    # 获取配置参数
    header_row = config.get('header_row', 0) if 'config' in locals() else 0
    max_distance = config.get('max_distance', None)  # 台北数据集距离过滤
    
    if data_path.endswith('.xlsx'):
        if header_row > 0:
            # 使用指定的header行
            df = pd.read_excel(data_file, header=header_row)
        else:
            df = pd.read_excel(data_file)
    elif data_path.endswith('.csv'):
        if header_row > 0:
            # 对于CSV文件，需要先读取后手动处理
            df_raw = pd.read_csv(data_file, header=None)
            if header_row < len(df_raw):
                # 使用指定行作为列名
                df_raw.columns = df_raw.iloc[header_row]
                df = df_raw[header_row+1:].reset_index(drop=True)
            else:
                df = pd.read_csv(data_file)
        else:
            df = pd.read_csv(data_file)
    else:
        raise ValueError(f"不支持的文件格式: {data_path}")
    
    print(f"[INFO] 加载数据集: {data_path}")
    print(f"[INFO] 数据形状: {df.shape}")
    print(f"[INFO] 目标列: {target_column}")
    print(f"[INFO] 任务类型: {task_type}")
    
    # 数据清洗
    # 删除所有列都是NaN的行，而不是删除任何有NaN的行
    df = df.dropna(how='all')
    
    # 删除前两列（无用的Unnamed列）
    unnamed_cols = [col for col in df.columns if col.startswith('Unnamed:')]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
    
    # 处理投资决策数据集
    if '项目数据收集表' in data_path:
        print("[INFO] 投资决策数据集加载完成")
    
    # 处理分类任务的标签
    if task_type == 'classification':
        # 处理中文标签
        if target_column in df.columns:
            # 如果是字符串标签，转换为数值
            if df[target_column].dtype == 'object':
                label_mapping = {'是': 1, '否': 0, 'Yes': 1, 'No': 0}
                df[target_column] = df[target_column].map(label_mapping).fillna(df[target_column])

        # 确保目标列总是被保留（即使转换失败）
        if target_column in df.columns:
            target_values = df[target_column].copy()
            # 移除无法转换为数值的列（除了目标列）
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            # 确保包含目标列
            if target_column not in numeric_cols:
                numeric_cols = list(numeric_cols) + [target_column]
            df = df[numeric_cols]
            # 恢复目标列的值
            df[target_column] = target_values
    elif task_type == 'regression':
        # 回归任务也需要移除非数值列
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df = df[numeric_cols]

    # 投资决策数据集已经为分类任务，无需额外处理

    # 确保目标列存在
    if target_column not in df.columns:
        raise ValueError(f"目标列 '{target_column}' 不存在于数据中")

    # ========== 数据增强（统一使用gcimpute库） ==========
    if augmentation:
        print(f"[数据增强] 检测到{task_type}任务 + augmentation=True，开始应用Gaussian Copula数据增强...")

        try:
            from gcimpute.gaussian_copula import GaussianCopula
            import warnings
            warnings.filterwarnings('ignore')

            # 确保数据是数值类型
            for col in df.columns:
                if df[col].dtype == 'object':
                    if task_type == 'classification' and col == target_column:
                        # 分类任务的目标列：处理中文标签
                        label_mapping = {'是': 1, '否': 0, 'Yes': 1, 'No': 0}
                        df[col] = df[col].map(label_mapping)
                    else:
                        df[col] = pd.to_numeric(df[col], errors='coerce')

            # 保存原始数据
            df_original = df.copy()

            if task_type == 'classification':
                # ========== b42ec96版本：使用GaussianCopulaDataAugmentation类 ==========
                print("[数据增强] 检测到分类任务 + augmentation=True，开始数据增强...")
                try:
                    # 检查数据增强模块是否可用
                    if not AUGMENTATION_AVAILABLE or GaussianCopulaDataAugmentation is None:
                        raise ImportError("数据增强模块不可用，请检查 gcimpute 库是否安装")

                    # 保存原始数据用于调试
                    df_before_aug = df.copy()
                    print(f"[DEBUG] 增强前数据: {len(df_before_aug)} 样本, {df_before_aug.shape}")

                    # 创建增强器并执行完整增强流程（包含目标列）
                    augmenter = GaussianCopulaDataAugmentation(random_state=42)

                    # 使用augment方法（自动处理目标列）
                    df_augmented = augmenter.augment(
                        df,
                        target_column=target_column,
                        augment_factor=10,  # 增强到10倍大小
                        balance_classes=True  # 平衡类别
                    )

                    # 只取新增的样本（去掉原始数据）
                    df_augmented = df_augmented.iloc[len(df):]
                    print(f"[数据增强] 增广数据（新增样本）: {len(df_augmented)} 样本")

                    # 确保增强数据中没有NaN值（只删除全为NaN的行）
                    df_augmented = df_augmented.dropna(how='all')
                    print(f"[数据增强] 清洗后增强数据: {len(df_augmented)} 样本")

                    # 确保列名一致（只选择两数据集共有的列）
                    common_columns = list(set(df_before_aug.columns) & set(df_augmented.columns))
                    df_before_aug_aligned = df_before_aug[common_columns]
                    df_augmented_aligned = df_augmented[common_columns]
                    print(f"[DEBUG] 共有列数: {len(common_columns)}, 增广数据列名对齐完成")

                    # 合并原始数据和增强数据
                    df = pd.concat([df_before_aug_aligned, df_augmented_aligned], ignore_index=True)

                    print(f"[数据增强] 原始数据: {len(df_before_aug)} 样本")
                    print(f"[数据增强] 增强数据: {len(df_augmented)} 样本")
                    print(f"[数据增强] 合并后数据: {len(df)} 样本")

                    # 检查合并后是否有NaN
                    nan_count = df.isna().sum().sum()
                    print(f"[DEBUG] 合并后NaN总数: {nan_count}")

                    # 保存增强数据用于验证
                    os.makedirs('results', exist_ok=True)
                    df.to_excel('results/temp_augmented_data_classification.xlsx', index=False)
                    print(f"[数据增强] 增强数据已保存到: results/temp_augmented_data_classification.xlsx")

                    # 处理合并后的NaN值（用每列的均值填充）
                    print(f"[数据增强] 处理合并后的NaN值...")
                    nan_count_before = df.isna().sum().sum()
                    if nan_count_before > 0:
                        # 对每一列，用该列的均值填充NaN
                        for col in df.columns:
                            if df[col].isna().any():
                                # 跳过全为NaN的列
                                if df[col].isna().all():
                                    print(f"  [WARNING] 列 '{col}' 全为NaN，将被删除")
                                    df = df.drop(columns=[col])
                                else:
                                    # 用均值填充NaN
                                    col_mean = df[col].mean()
                                    df[col] = df[col].fillna(col_mean)
                        nan_count_after = df.isna().sum().sum()
                        print(f"  [数据增强] NaN处理: {nan_count_before} -> {nan_count_after}")

                    print("[数据增强] 数据清洗完成，继续后续流程")

                except ImportError:
                    print("[WARNING] 未安装 gcimpute 库，跳过数据增强")
                    print("  安装方法: pip install gcimpute")
                except Exception as e:
                    print(f"[WARNING] 数据增强失败: {e}")
                    import traceback
                    traceback.print_exc()

            else:  # regression
                # 回归任务：删除目标列为NaN的行
                df_clean = df.dropna(subset=[target_column])
                print(f"[增强前数据]: {len(df_clean)} 个样本")

                # 记录原始样本的索引（用于生成group标签）
                original_indices = list(range(len(df_clean)))

                if len(df_clean) == 0:
                    print("[WARNING] 清洗后没有有效样本，跳过数据增强")
                else:
                    # 分离特征和目标
                    feature_cols = [col for col in df_clean.columns if col != target_column]

                    # 确保特征列都是数值类型且无NaN
                    for col in feature_cols:
                        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

                    # 再次删除包含NaN的行
                    df_clean = df_clean.dropna()

                    if len(df_clean) == 0:
                        print("[WARNING] 特征清洗后没有有效样本，跳过数据增强")
                    else:
                        X_aug = df_clean[feature_cols].values
                        y_aug = df_clean[target_column].values

                        print(f"  特征数: {X_aug.shape[1]}")

                        # 合并特征和目标进行增广
                        data_for_augmentation = np.column_stack([X_aug, y_aug]).astype(float)
                        data_for_augmentation = np.nan_to_num(data_for_augmentation, nan=0.0, posinf=1e6, neginf=-1e6)

                        print(f"  数据形状: {data_for_augmentation.shape}")

                        # 使用Gaussian Copula进行增广
                        gc_model = GaussianCopula(
                            verbose=0,
                            training_mode='standard',
                            tol=0.01,
                            max_iter=100
                        )

                        n_features = data_for_augmentation.shape[1]
                        continuous_indices = list(range(n_features))
                        gc_model.fit(data_for_augmentation, continuous=continuous_indices)

                        # 采样生成新数据（生成639个样本，加上原始71个=710个）
                        n_samples_to_generate = len(data_for_augmentation) * 9  # 9倍，加上原始数据=10倍
                        X_template = np.full((n_samples_to_generate, n_features), np.nan)
                        augmented_data = gc_model.sample_imputation(X=X_template, num=1)

                        # 生成group标签（循环使用原始索引）
                        groups_augmented = np.array([original_indices[i % len(original_indices)] for i in range(n_samples_to_generate)])

                        if augmented_data.ndim == 3:
                            augmented_data = augmented_data[:, :, 0]

                        print(f"[Gaussian Copula 增强完成]")
                        print(f"  原始数据形状: {data_for_augmentation.shape}")
                        print(f"  生成数据形状: {augmented_data.shape}")

                        # 更新数据集（augmented_data已经包含所有列，包括目标列）
                        X_aug_new = augmented_data[:, :-1]  # 除了最后一列是特征
                        y_aug_new = augmented_data[:, -1]   # 最后一列是目标

                        # 重建DataFrame
                        df_augmented = pd.DataFrame(X_aug_new, columns=feature_cols)
                        df_augmented[target_column] = y_aug_new

                        # 合并原始和增强数据（总共710个样本）
                        df = pd.concat([df_clean, df_augmented], ignore_index=True)

                        # 生成完整的group标签
                        groups = np.concatenate([original_indices, groups_augmented])
                        print(f"[增强后数据]: 总计 {len(df)} 个样本")
                        print(f"[Group标签]: 已生成 {len(groups)} 个group标签 (0-{len(original_indices)-1})")

        except ImportError as e:
            print(f"[WARNING] 导入失败: {e}")
            print("  请确保已安装: pip install gcimpute")
        except Exception as e:
            print(f"[WARNING] 数据增强失败: {e}")
            import traceback
            traceback.print_exc()
    elif not augmentation:
        print("[数据增强] 数据增强未启用（augmentation=False）")

    # ========== 如果不需要数据增强，也要生成groups ==========
    if return_groups and 'groups' not in locals():
        # 没有增强数据，每个样本就是自己的group
        groups = np.arange(len(df))
        print(f"[Group标签]: 已生成 {len(groups)} 个group标签（无增强数据）")

    # ========== 数据类型转换和清洗 ==========
    # 移除无法转换为数值的列（对于所有任务类型）
    # 先尝试识别包含非数值数据的列
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                # 尝试转换为数值
                df[col] = pd.to_numeric(df[col], errors='coerce')
            except:
                # 如果转换失败，记录并删除该列
                print(f"[WARNING] 列 '{col}' 包含无法转换的字符串，将被删除")
                df = df.drop(columns=[col])

    # 删除全是NaN的列（避免因为某些列无法转换而导致所有行被删除）
    all_nan_cols = [col for col in df.columns if df[col].isna().all()]
    if all_nan_cols:
        print(f"[INFO] 删除全是NaN的列: {all_nan_cols}")
        df = df.drop(columns=all_nan_cols)

    # 删除包含NaN的行
    df = df.dropna()

    # 现在安全地转换为float
    df = df.astype(float)

    # 分离特征和目标变量
    y = df[target_column].values
    X = df.drop(columns=[target_column])

    # 根据任务类型进行不同的预处理
    if task_type == 'classification':
        print(f"[INFO] 投资决策分类数据集：{len(y)}条记录")
        print(f"[INFO] 类别分布：类别1有{(y == 1).sum()}个样本，类别0有{(y == 0).sum()}个样本")
        # 分类任务通常不需要对目标变量进行标准化，但可以对特征进行标准化
        if apply_scaling:
            X = DecimalScaler(X)
            print("[INFO] 特征数据标准化完成")
        else:
            print("[INFO] 跳过特征数据标准化（apply_scaling=False）")
    else:  # regression
        print(f"[INFO] 投资决策回归数据集：{len(y)}条记录")
        print(f"[INFO] 目标变量范围：{y.min():.2f} - {y.max():.2f}")
        # 回归任务的特征标准化
        if apply_scaling:
            X = DecimalScaler(X)
            print("[INFO] 特征数据标准化完成")
        else:
            print("[INFO] 跳过特征数据标准化（apply_scaling=False）")
    
    # 投资决策数据集特征工程：使用原有特征，无需额外处理
    print("[INFO] 使用原有特征进行建模")
    
    # 应用对数变换（如果配置了需要变换的特征）
    log_transform_features = config.get('log_transform_features', [])
    if log_transform_features:
        # 确保X是DataFrame以便进行对数变换
        if hasattr(X, 'columns'):
            X_df = X
        else:
            # X是numpy数组，转换为DataFrame
            X_df = pd.DataFrame(X)
            
        for feature in log_transform_features:
            # 处理列名匹配
            if isinstance(feature, str):
                # 如果feature是字符串，需要匹配column名
                if hasattr(X_df, 'columns') and feature in X_df.columns:
                    col_idx = X_df.columns.get_loc(feature)
                    col_data = X_df.iloc[:, col_idx]
                else:
                    # 尝试匹配原始特征名
                    continue
            else:
                # 如果feature是索引
                if feature < X_df.shape[1]:
                    col_data = X_df.iloc[:, feature]
                else:
                    continue
            
            # 确保特征值都为正数
            min_val = col_data.min()
            if min_val <= 0:
                print(f"[警告] 特征{feature}包含非正值，无法应用对数变换")
            else:
                if hasattr(X_df, 'columns') and isinstance(feature, str) and feature in X_df.columns:
                    X_df[feature] = np.log1p(X_df[feature])
                else:
                    # 直接修改数组
                    col_data = np.log1p(col_data)
                    if hasattr(X_df, 'columns'):
                        X_df.iloc[:, col_idx] = col_data
                    else:
                        X_df[:, col_idx] = col_data
                print(f"[INFO] 对数变换已应用于特征: {feature}")
        
        # 更新X为numpy数组
        X = X_df.values
    
    # 确保所有特征名称正确 - X已经是numpy数组，不需要列名
    
# 特征选择（仅在指定时进行，避免数据泄漏）
    if do_feature_selection:
        if task_type == 'regression':
            # 回归任务：避免过度过滤，确保至少保留所有特征
            if X.shape[1] > 1:
                # 计算相关系数
                df_temp = pd.DataFrame(X)
                correlations = abs(df_temp.corrwith(pd.Series(y)))
                threshold = 0.1  # 降低阈值避免过滤所有特征
                selected_features = correlations >= threshold

                if selected_features.sum() == 0:
                    # 如果没有特征通过阈值，保留所有特征
                    print(f"[INFO] 特征选择：无特征通过阈值{threshold}，保留所有{X.shape[1]}个特征")
                else:
                    selected_indices = [i for i, selected in enumerate(selected_features) if selected]
                    X = X[:, selected_indices]
                    print(f"[INFO] 回归特征选择：保留 {len(selected_indices)}/{X.shape[1]} 个特征")
        elif task_type == 'classification':
            # 分类任务：使用固定相关性阈值0.3
            if X.shape[1] > 1:
                df_temp = pd.DataFrame(X)
                correlations = abs(df_temp.corrwith(pd.Series(y)))
                threshold = 0.3  # 固定阈值
                selected_features = correlations > threshold

                # 确保至少保留1个特征
                if selected_features.sum() == 0:
                    selected_indices = list(range(X.shape[1]))
                    print(f"[INFO] 无特征通过阈值，保留所有{X.shape[1]}个特征")
                else:
                    selected_indices = [i for i, selected in enumerate(selected_features) if selected]
                    print(f"[INFO] 分类特征选择：保留 {len(selected_indices)}/{X.shape[1]} 个特征")

                if isinstance(X, pd.DataFrame):
                    X = X.iloc[:, selected_indices]
                else:
                    X = X[:, selected_indices]
                print(f"[INFO] 相关性阈值：{threshold}")
    else:
        print(f"[INFO] 特征选择：跳过（将在交叉验证内部进行以避免数据泄漏）")

    # 只在 apply_scaling=True 时进行全局标准化
    # 对于分类任务的交叉验证，应该在fold内部进行标准化以避免数据泄漏
    if apply_scaling:
        # 恢复原始DecimalScaler但增强数值稳定性
        X = DecimalScaler(X)
        print(f"[INFO] 全局标准化完成（注意：分类任务建议在交叉验证fold内部进行标准化）")
    else:
        print(f"[INFO] 跳过全局标准化（将在交叉验证fold内部进行）")

    # 确保数据在合理范围内，避免极端值影响log/tan
    X = np.array(X, dtype=float)
    
    # 为log和tan添加边界保护
    # log需要正值，tan需要避免π/2 + kπ
    X = np.clip(X, -1e2, 1e2)  # 限制范围避免极值
    
    # 为log添加小偏移确保正值
    X = np.where(X <= 0, X + 1e-3, X)
    
    print(f"[INFO] 使用DecimalScaler，边界保护增强")
    
    print(f"[INFO] 处理后特征数: {X.shape[1]}")
    print(f"[INFO] 处理后样本数: {X.shape[0]}")

    # 根据return_groups参数决定返回值
    if return_groups:
        if 'groups' in locals():
            return X, y, df, config, groups
        else:
            # 如果没有生成groups（例如没有增强且未显式请求），则现在生成
            groups = np.arange(len(df))
            return X, y, df, config, groups
    else:
        return X, y, df, config

def split_data(X, y, test_size=0.2, random_state=42):
    """分割训练集和测试集"""
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    return X_train, X_test, y_train, y_test