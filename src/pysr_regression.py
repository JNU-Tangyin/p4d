"""
PySR符号回归实现
提供与SymbolicRegressionModel相同的接口，便于替换使用
"""

import numpy as np
import pandas as pd


class PySRRegressionModel:
    """PySR符号回归模型类"""

    def __init__(self, config_name='default', seed=0, niterations=100, populations=15):
        """
        初始化PySR符号回归模型

        Args:
            config_name: str, 配置名称（保留参数名以兼容）
            seed: int, 随机种子
            niterations: int, PySR迭代次数
            populations: int, PySR种群数量
        """
        self.config_name = config_name
        self.seed = seed
        self.niterations = niterations
        self.populations = populations
        self.model = None
        self.expression = None
        self.X_names = None

    def fit(self, X_train, y_train, X_names=None, y_name="y",
            op_names=None, epochs=10, parallel_mode=False):
        """
        训练PySR符号回归模型

        Args:
            X_train: np.ndarray, 训练特征数据 (samples x features) 或 (features x samples)
            y_train: np.ndarray, 训练目标数据
            X_names: list, 特征名称列表
            y_name: str, 目标变量名称（PySR不使用，保留参数）
            op_names: list, 操作符名称列表
            epochs: int, 训练轮数（PySR使用niterations，此参数用于估算）
            parallel_mode: bool, 是否使用并行模式

        Returns:
            self.expression: 最佳表达式对象
        """
        from pysr import PySRRegressor

        # 设置随机种子
        np.random.seed(self.seed)

        # 处理X_train格式 - 与E1保持完全一致
        # PhySO使用 (features x samples)，PySR使用 (samples x features)
        # 判断：如果行数 < 列数，说明是(特征×样本)格式，需要转置
        if X_train.shape[0] < X_train.shape[1]:
            # 是 (features x samples) 格式，需要转置为 (samples x features)
            X_train = X_train.T
            print(f"[PySRRegressionModel] 转置训练数据: {X_train.shape}")

        # 设置特征名称（必须在转置之后！）
        if X_names is None:
            X_names = [f'x{i}' for i in range(X_train.shape[1])]
        else:
            # 如果提供了X_names，确保其长度与特征数匹配
            if len(X_names) != X_train.shape[1]:
                # 长度不匹配，使用默认名称
                X_names = [f'x{i}' for i in range(X_train.shape[1])]
        self.X_names = X_names

        # 设置操作符（与E1保持一致）
        if op_names is None:
            # 默认操作符集（与E1一致，移除abs）
            unary_operators = ["sin", "cos", "exp", "log", "sqrt"]
            binary_operators = ["+", "-", "*", "/"]
        else:
            # 从op_names映射到PySR操作符
            op_map = {
                "add": "+", "sub": "-", "mul": "*", "div": "/",
                "sin": "sin", "cos": "cos", "tan": "tan",
                "log": "log", "exp": "exp", "sqrt": "sqrt",
                "abs": "abs", "neg": "neg", "inv": "inv",
                "n2": "square"
            }
            unary_operators = []
            binary_operators = []
            for op in op_names:
                if op in ["sin", "cos", "tan", "log", "exp", "sqrt", "abs"]:
                    unary_operators.append(op)
                elif op in ["add", "sub", "mul", "div"]:
                    binary_operators.append(op_map.get(op, op))

        # 创建PySR模型（与E1保持一致）
        self.model = PySRRegressor(
            niterations=self.niterations,
            populations=self.populations,
            random_state=self.seed,
            deterministic=True,
            parallelism='parallel' if parallel_mode else 'serial',
            unary_operators=unary_operators,
            binary_operators=binary_operators,
            elementwise_loss="loss(x, y) = (x - y)^2"
            # 移除maxsize限制，与E1保持一致
        )

        # 训练模型
        self.model.fit(X_train, y_train)

        # 保存最佳表达式
        self.expression = self.model

        return self.expression

    def get_best_expression(self):
        """获取最佳表达式"""
        if self.model is None:
            raise ValueError("Model has not been trained yet")

        # PySR的最佳表达式
        best_program = self.model.get_best()

        if best_program is None:
            return {
                'expression': None,
                'sympy_expression': None,
                'clean_expression': None,
                'str_expression': 'No expression found'
            }

        # 获取字符串形式的表达式
        str_expr = self.model.sympy()

        return {
            'expression': best_program,
            'sympy_expression': str_expr,
            'clean_expression': str(best_program),
            'str_expression': str(str_expr)
        }

    def predict(self, X):
        """
        使用训练好的模型进行预测（直接调用原生PySR，与E1一致）

        Args:
            X: np.ndarray, 输入特征数据 (features x samples) - PhySO格式

        Returns:
            np.ndarray, 预测结果
        """
        if self.model is None:
            raise ValueError("Model has not been trained yet")

        # 与E1保持一致：输入是(特征×样本)格式，需要转置为(样本×特征)
        # 简化逻辑：始终转置，因为我们的输入格式固定为(特征×样本)
        X_input = X.T

        # 直接调用原生PySR的predict（与E1完全一致）
        predictions = self.model.predict(X_input)

        # 处理可能的异常值
        predictions = np.nan_to_num(predictions, nan=0.0, posinf=1e6, neginf=-1e6)

        return predictions

    def predict_proba(self, X):
        """
        预测概率（用于分类任务）- 与E1完全一致

        Args:
            X: np.ndarray, 输入特征数据 (features x samples) - PhySO格式

        Returns:
            np.ndarray, 预测概率 [0, 1]
        """
        # 获取连续预测值
        predictions = self.predict(X)

        # 使用sigmoid转换到[0, 1]（与E1完全一致）
        probas = 1 / (1 + np.exp(-predictions))

        # 裁剪到有效范围
        probas = np.clip(probas, 0.0, 1.0)

        return probas

    def get_model(self):
        """获取底层PySR模型对象"""
        return self.model

    def get_params(self):
        """获取模型参数"""
        return {
            'seed': self.seed,
            'niterations': self.niterations,
            'populations': self.populations,
            'config_name': self.config_name
        }

    def score(self, X, y):
        """
        计算R²分数

        Args:
            X: np.ndarray, 输入特征数据
            y: np.ndarray, 真实标签

        Returns:
            float, R²分数
        """
        predictions = self.predict(X)
        from sklearn.metrics import r2_score
        return r2_score(y, predictions)


class PySRRuntimeConfig:
    """PySR运行时配置类（与PhySO config对应）"""

    def __init__(self):
        """初始化默认配置"""
        self.niterations = 100
        self.populations = 15
        self.unary_operators = ["sin", "cos", "exp", "log", "sqrt", "abs"]
        self.binary_operators = ["+", "-", "*", "/"]
        self.maxsize = 20
        self.parallel_mode = False


# 默认配置实例
default_config = PySRRuntimeConfig()
