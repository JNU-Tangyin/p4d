#!/usr/bin/env python3
"""
Gaussian Copula 数据增强脚本
使用 gcimpute 库将数据集增强10倍

基于:
- Zhao, Y. and Udell, M. Missing value imputation for mixed data via Gaussian copula, KDD 2020.
- GitHub: https://github.com/udellgroup/gcimpute

安装:
    pip install gcimpute
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Dict

# 添加项目根目录到路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)


class GaussianCopulaDataAugmentation:
    """
    使用 Gaussian Copula 进行数据增强的类

    核心思想：
    1. 使用 Gaussian Copula 拟合原始数据的联合分布
    2. 从拟合的分布中采样生成新样本
    3. 保持原始数据的统计特性（均值、方差、相关性等）
    """

    def __init__(self, random_state: int = 42):
        """
        初始化

        Args:
            random_state: 随机种子
        """
        self.random_state = random_state
        self.model = None
        self.original_data = None
        self.augmented_data = None
        self.feature_info = {}

    def _preprocess_data(self, df: pd.DataFrame, target_column: str) -> Tuple[np.ndarray, List, Dict]:
        """
        预处理数据，识别特征类型

        Args:
            df: 原始数据 DataFrame
            target_column: 目标列名

        Returns:
            X_clean: 清洗后的特征数组
            feature_names: 特征名称列表
            feature_info: 特征类型信息
        """
        # 删除无用的列
        unnamed_cols = [col for col in df.columns if col.startswith('Unnamed')]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)

        # 删除全是 NaN 的行
        df = df.dropna(how='all')

        # 分离特征和目标
        if target_column in df.columns:
            y = df[target_column].copy()
            X = df.drop(columns=[target_column])
        else:
            y = None
            X = df.copy()

        # 转换目标列（如果是中文标签）
        if y is not None and y.dtype == 'object':
            label_mapping = {'是': 1, '否': 0, 'Yes': 1, 'No': 0}
            y = y.map(label_mapping)

        # 处理特征列
        feature_names = []
        feature_types = []  # 'continuous', 'ordinal'

        for col in X.columns:
            # 转换为数值
            if X[col].dtype == 'object':
                X[col] = pd.to_numeric(X[col], errors='coerce')

            # 删除全是 NaN 的列
            if X[col].isna().all():
                continue

            # 填充缺失值（使用中位数）
            if X[col].isna().any():
                median_val = X[col].median()
                X[col] = X[col].fillna(median_val)

            # 判断特征类型
            unique_vals = X[col].dropna().unique()
            n_unique = len(unique_vals)

            # 检查是否为常数列或接近常数列（方差过小）
            if n_unique == 1:
                # 常数列，跳过
                continue

            # 检查方差是否过小（会导致gcimpute边界问题）
            std_val = X[col].std()
            if std_val < 0.001:
                # 方差极小，跳过该列
                continue

            # 对于序数变量，需要更严格的检查
            if n_unique <= 10:
                # 检查唯一值之间的间隔是否过小
                unique_sorted = np.sort(unique_vals)
                min_diff = np.min(np.diff(unique_sorted))
                if min_diff < 0.01:
                    # 间隔过小，可能导致边界问题
                    continue
                feature_types.append('ordinal')
            else:
                # 连续变量，检查方差
                if std_val < 0.1:
                    # 方差较小，可能导致数值不稳定
                    continue
                feature_types.append('continuous')

            feature_names.append(col)

        # 删除包含 NaN 的行
        X_clean = X[feature_names].dropna()

        # 获取对应的 y
        if y is not None:
            y_clean = y.loc[X_clean.index]
        else:
            y_clean = None

        # 保存特征信息
        self.feature_info = {
            'feature_names': feature_names,
            'feature_types': feature_types,
            'n_continuous': sum(1 for t in feature_types if t == 'continuous'),
            'n_ordinal': sum(1 for t in feature_types if t == 'ordinal')
        }

        return X_clean.values, feature_names, feature_types, y_clean

    def fit(self, df: pd.DataFrame, target_column: str = '是否应投资该项目'):
        """
        拟合 Gaussian Copula 模型

        Args:
            df: 原始数据 DataFrame
            target_column: 目标列名
        """
        print("[Gaussian Copula 数据增强] 开始拟合模型...")

        # 预处理数据
        X_clean, feature_names, feature_types, y_clean = self._preprocess_data(df, target_column)

        self.original_data = {
            'X': X_clean,
            'y': y_clean,
            'feature_names': feature_names,
            'feature_types': feature_types
        }

        print(f"  原始数据形状: {X_clean.shape}")
        print(f"  连续特征数: {self.feature_info['n_continuous']}")
        print(f"  序数特征数: {self.feature_info['n_ordinal']}")

        # 使用 gcimpute 拟合模型（方案1：强制所有列按 continuous 处理）
        try:
            from gcimpute.gaussian_copula import GaussianCopula

            # 创建模型
            self.model = GaussianCopula(
                verbose=1,
                training_mode='standard',
                tol=0.01,
                max_iter=100
            )

            # 关键修改：强制所有列按 continuous 处理，避免 ordinal 边界问题
            n_features = X_clean.shape[1]
            continuous_indices = list(range(n_features))

            self.model.fit(
                X=X_clean,
                continuous=continuous_indices  # 显式指定所有列为 continuous
            )

            print("  模型拟合完成!")
        except ImportError:
            print("[ERROR] 未安装 gcimpute，请运行: pip install gcimpute")
            raise
        except Exception as e:
            print(f"[ERROR] 模型拟合失败: {e}")
            import traceback
            traceback.print_exc()
            raise

    def generate_samples(self, n_samples: int) -> pd.DataFrame:
        """
        生成新样本

        Args:
            n_samples: 要生成的样本数量

        Returns:
            生成的样本 DataFrame
        """
        if self.model is None:
            raise ValueError("请先调用 fit() 方法拟合模型")

        print(f"[Gaussian Copula 数据增强] 生成 {n_samples} 个新样本...")

        # 使用 gcimpute 的 sample_imputation 方法生成新样本
        # sample_imputation 需要一个带有 NaN 的模板数组
        X_template = np.full((n_samples, len(self.original_data['feature_names'])), np.nan)

        # 生成新样本（num参数控制采样次数，默认5）
        X_generated = self.model.sample_imputation(
            X=X_template,
            num=1  # 每个NaN位置采样1次
        )

        # 转换为 DataFrame（处理可能的额外维度）
        if X_generated.ndim == 3:
            # 如果是3D数组（samples, features, num），取num=1的结果
            X_generated = X_generated[:, :, 0]
        elif X_generated.ndim == 1:
            # 如果是1D数组，reshape为2D
            X_generated = X_generated.reshape(-1, 1)

        generated_df = pd.DataFrame(
            X_generated,
            columns=self.original_data['feature_names']
        )

        print(f"  生成完成! 形状: {generated_df.shape}")

        return generated_df

    def augment(self, df: pd.DataFrame, target_column: str = '是否应投资该项目',
                augment_factor: int = 10, balance_classes: bool = True) -> pd.DataFrame:
        """
        执行数据增强（完整的流程）

        Args:
            df: 原始数据 DataFrame
            target_column: 目标列名
            augment_factor: 增强倍数（10倍表示增强到10倍大小）
            balance_classes: 是否平衡类别

        Returns:
            增强后的数据 DataFrame
        """
        # 拟合模型
        self.fit(df, target_column)

        # 计算需要生成的样本数
        n_original = len(df)
        n_total_target = n_original * augment_factor

        if balance_classes and self.original_data['y'] is not None:
            # 按类别比例生成样本
            y_counts = self.original_data['y'].value_counts()
            n_samples_per_class = {}

            for class_val, count in y_counts.items():
                # 计算该类别在增强数据集中的目标数量
                target_count = int(count * augment_factor)
                n_samples_per_class[class_val] = target_count - count

            print(f"\n[类别平衡增强]")
            for class_val, n_gen in n_samples_per_class.items():
                print(f"  类别 {class_val}: 生成 {n_gen} 个新样本")

            # 为每个类别生成样本
            all_generated_samples = []
            all_generated_labels = []

            for class_val, n_gen in n_samples_per_class.items():
                if n_gen > 0:
                    # 使用 sample_imputation 方法生成新样本
                    X_template = np.full((n_gen, len(self.original_data['feature_names'])), np.nan)
                    X_generated = self.model.sample_imputation(X=X_template, num=1)

                    # 处理可能的额外维度
                    if X_generated.ndim == 3:
                        X_generated = X_generated[:, :, 0]

                    all_generated_samples.append(X_generated)
                    all_generated_labels.extend([class_val] * n_gen)

            # 合并生成的样本
            X_all_generated = np.vstack(all_generated_samples)
            y_all_generated = np.array(all_generated_labels)

        else:
            # 直接生成指定数量的样本
            n_generate = n_total_target - n_original
            X_all_generated = self.generate_samples(n_generate)

            # 对于目标变量，使用原始分布
            if self.original_data['y'] is not None:
                # 按原始分布采样
                y_probs = self.original_data['y'].value_counts(normalize=True)
                y_all_generated = np.random.choice(
                    y_probs.index,
                    size=n_total_target - n_original,
                    p=y_probs.values,
                    replace=True
                )
            else:
                y_all_generated = None

        # 构建生成的数据 DataFrame
        generated_df = pd.DataFrame(
            X_all_generated,
            columns=self.original_data['feature_names']
        )

        # 添加目标列（确保列名是字符串）
        if y_all_generated is not None:
            generated_df[str(target_column)] = y_all_generated

        # 确保原始数据的列名也是字符串
        df.columns = [str(col) for col in df.columns]

        # 转换原始数据的目标列（如果是中文标签）
        if str(target_column) in df.columns and df[str(target_column)].dtype == 'object':
            label_mapping = {'是': 1, '否': 0, 'Yes': 1, 'No': 0}
            df[str(target_column)] = df[str(target_column)].map(label_mapping)
            # 确保转换后的列是数值类型
            df[str(target_column)] = pd.to_numeric(df[str(target_column)], errors='coerce')

        # 合并原始数据和生成数据
        augmented_df = pd.concat([df, generated_df], ignore_index=True)

        # 清理 Unnamed 列
        unnamed_cols = [col for col in augmented_df.columns if str(col).startswith('Unnamed')]
        if unnamed_cols:
            augmented_df = augmented_df.drop(columns=unnamed_cols)

        print(f"\n[数据增强完成]")
        print(f"  原始样本数: {n_original}")
        print(f"  生成样本数: {len(generated_df)}")
        print(f"  增强后样本数: {len(augmented_df)}")

        self.augmented_data = augmented_df

        return augmented_df

    def validate_augmentation(self, original_df: pd.DataFrame, augmented_df: pd.DataFrame,
                             target_column: str = '是否应投资该项目',
                             save_dir: str = None):
        """
        验证数据增强效果

        Args:
            original_df: 原始数据
            augmented_df: 增强后的数据
            target_column: 目标列名
            save_dir: 保存可视化图表的目录
        """
        print("\n[验证数据增强效果]")

        # 获取特征名（排除目标列和Unnamed列）
        feature_cols = [col for col in augmented_df.columns
                        if col != target_column and not col.startswith('Unnamed')]

        # 选择数值特征进行对比
        numeric_cols = []
        for col in feature_cols:
            try:
                pd.to_numeric(augmented_df[col])
                numeric_cols.append(col)
            except:
                pass

        # 选择前6个重要特征进行可视化
        plot_features = numeric_cols[:6]

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

            # 设置中文字体
            plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False

            # 创建对比图
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            fig.suptitle('原始数据 vs 增强数据 分布对比', fontsize=16)

            for idx, col in enumerate(plot_features):
                ax = axes[idx // 3, idx % 3]

                # 绘制原始数据的分布
                original_vals = pd.to_numeric(original_df[col], errors='coerce').dropna()
                augmented_vals = pd.to_numeric(augmented_df[col], errors='coerce').dropna()

                ax.hist(original_vals, bins=20, alpha=0.5, label='原始数据', color='blue')
                ax.hist(augmented_vals, bins=20, alpha=0.5, label='增强数据', color='orange')
                ax.set_xlabel(col)
                ax.set_ylabel('频数')
                ax.legend()
                ax.set_title(f'{col} 分布对比')

            plt.tight_layout()
            save_path = os.path.join(save_dir, 'augmentation_distribution_comparison.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"  分布对比图已保存: {save_path}")

        # 统计对比
        print("\n[统计特性对比]")
        print(f"{'特征':<20} {'原始均值':<12} {'增强均值':<12} {'原始标准差':<12} {'增强标准差':<12}")
        print("-" * 70)

        for col in plot_features:
            original_vals = pd.to_numeric(original_df[col], errors='coerce').dropna()
            augmented_vals = pd.to_numeric(augmented_df[col], errors='coerce').dropna()

            print(f"{col:<20} {original_vals.mean():<12.4f} {augmented_vals.mean():<12.4f} "
                  f"{original_vals.std():<12.4f} {augmented_vals.std():<12.4f}")

        # 类别分布对比
        if target_column in original_df.columns and target_column in augmented_df.columns:
            print("\n[类别分布对比]")
            original_counts = original_df[target_column].value_counts()
            augmented_counts = augmented_df[target_column].value_counts()

            print(f"{'类别':<10} {'原始数量':<12} {'增强数量':<12} {'原始比例':<12} {'增强比例':<12}")
            print("-" * 60)

            # 获取所有类别（确保类型一致）
            all_classes = set(original_counts.index) | set(augmented_counts.index)

            # 转换为字符串排序，避免类型比较错误
            all_classes = sorted([str(c) for c in all_classes])

            for val_str in all_classes:
                # 尝试转换回原始类型
                try:
                    val = int(val_str)
                except:
                    val = val_str

                orig_count = original_counts.get(val, 0)
                aug_count = augmented_counts.get(val, 0)
                orig_pct = orig_count / len(original_df) * 100
                aug_pct = aug_count / len(augmented_df) * 100

                print(f"{val:<10} {orig_count:<12} {aug_count:<12} {orig_pct:<12.2f}% {aug_pct:<12.2f}%")


def main():
    """主函数：演示 Gaussian Copula 数据增强"""
    import argparse

    parser = argparse.ArgumentParser(description='Gaussian Copula 数据增强')
    parser.add_argument('--data_path', type=str, default='data/项目数据收集表v2.0.xlsx',
                       help='原始数据路径')
    parser.add_argument('--target_column', type=str, default='是否应投资该项目',
                       help='目标列名')
    parser.add_argument('--augment_factor', type=int, default=10,
                       help='增强倍数')
    parser.add_argument('--output_path', type=str, default='data/项目数据收集表v2.0_augmented.xlsx',
                       help='输出数据路径')
    parser.add_argument('--random_state', type=int, default=42,
                       help='随机种子')

    args = parser.parse_args()

    print("="*60)
    print("Gaussian Copula 数据增强")
    print("="*60)

    # 加载原始数据
    print(f"\n[步骤1] 加载原始数据: {args.data_path}")
    data_path = os.path.join(PROJECT_ROOT, args.data_path)
    original_df = pd.read_excel(data_path, header=2)

    print(f"  原始数据形状: {original_df.shape}")

    # 执行数据增强
    print(f"\n[步骤2] 执行数据增强...")
    augmenter = GaussianCopulaDataAugmentation(random_state=args.random_state)

    augmented_df = augmenter.augment(
        df=original_df,
        target_column=args.target_column,
        augment_factor=args.augment_factor,
        balance_classes=True
    )

    # 保存增强后的数据
    print(f"\n[步骤3] 保存增强数据: {args.output_path}")
    output_path = os.path.join(PROJECT_ROOT, args.output_path)
    augmented_df.to_excel(output_path, index=False)

    # 验证增强效果
    print(f"\n[步骤4] 验证增强效果...")
    save_dir = os.path.join(PROJECT_ROOT, 'results', 'gaussian_copula_augmentation')
    augmenter.validate_augmentation(
        original_df=original_df,
        augmented_df=augmented_df,
        target_column=args.target_column,
        save_dir=save_dir
    )

    print("\n" + "="*60)
    print("数据增强完成!")
    print(f"增强后的数据已保存到: {output_path}")
    print("="*60)


if __name__ == "__main__":
    main()
