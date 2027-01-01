"""
计时工具模块 - 提供精确的训练和推理时间测量
"""

import time
import numpy as np


class Timer:
    """精确计时器类"""

    def __init__(self):
        self.start_time = None
        self.end_time = None
        self.elapsed = None

    def start(self):
        """开始计时"""
        self.start_time = time.perf_counter()
        return self

    def stop(self):
        """停止计时"""
        self.end_time = time.perf_counter()
        self.elapsed = self.end_time - self.start_time
        return self.elapsed

    def get_duration(self):
        """获取耗时（秒）"""
        if self.elapsed is None:
            if self.start_time is None:
                raise ValueError("Timer has not been started")
            else:
                # 还在运行中，计算当前耗时
                return time.perf_counter() - self.start_time
        return self.elapsed


def measure_inference_time(model, X_test, n_iterations=1000):
    """
    测量单样本推理时间

    Args:
        model: 训练好的模型
        X_test: 测试集数据 (特征数×样本数)
        n_iterations: 重复次数

    Returns:
        avg_time: 平均单样本推理时间（秒）
    """
    durations = []

    # 随机抽样
    n_samples = X_test.shape[1]
    for _ in range(n_iterations):
        sample_idx = np.random.randint(0, n_samples)
        x_sample = X_test[:, sample_idx:sample_idx+1]

        # 计时
        start = time.perf_counter()
        _ = model.predict(x_sample)
        end = time.perf_counter()

        durations.append(end - start)

    avg_time = np.mean(durations)
    std_time = np.std(durations)

    return avg_time, std_time


def format_time(seconds):
    """
    格式化时间显示

    Args:
        seconds: 秒数

    Returns:
        formatted_time: 格式化的时间字符串
    """
    if seconds < 60:
        return f"{seconds:.2f}s"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.2f}m"
    else:
        hours = seconds / 3600
        return f"{hours:.2f}h"
