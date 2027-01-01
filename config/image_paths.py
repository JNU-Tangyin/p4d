"""
统一图片路径配置
为PySR绘图脚本提供统一的图片存储路径
"""

import os
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.parent.absolute()

# PySR图片路径配置
IMAGE_PATHS = {
    'pysr_decision_boundaries': 'figures/pysr/decision_boundaries/',
    'pysr_pca_analysis': 'figures/pysr/pca_analysis/',
    'pysr_sensitivity': 'figures/pysr/sensitivity/',
    'pysr_derivative': 'figures/pysr/derivative/',
    'pysr_extremum': 'figures/pysr/extremum/',
    'pysr_interpretability': 'figures/pysr/interpretability/',
}


def get_image_path(key: str, filename: str = None) -> str:
    """
    获取图片的完整路径

    Args:
        key: IMAGE_PATHS中的键
        filename: 图片文件名（可选）

    Returns:
        如果提供filename，返回完整路径；否则返回目录路径
    """
    if key not in IMAGE_PATHS:
        raise ValueError(f"未知的图片路径键: {key}")

    # 获取相对路径
    relative_path = IMAGE_PATHS[key]

    # 转换为绝对路径
    abs_path = os.path.join(PROJECT_ROOT, relative_path)

    # 确保目录存在
    os.makedirs(abs_path, exist_ok=True)

    if filename:
        return os.path.join(abs_path, filename)
    return abs_path


def ensure_pysr_directories():
    """确保所有PySR图片目录都存在"""
    for key, path in IMAGE_PATHS.items():
        abs_path = os.path.join(PROJECT_ROOT, path)
        os.makedirs(abs_path, exist_ok=True)


# 自动创建所有PySR图片目录
if __name__ == "__main__":
    ensure_pysr_directories()
    print("PySR图片目录已创建:")
    for key, path in IMAGE_PATHS.items():
        print(f"  {key}: {path}")
