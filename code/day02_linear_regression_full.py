"""
Day 02 极简保姆级手撕代码：线性回归全栈实现（正规方程 / 岭回归 / SVD 伪逆 / Mini-batch SGD / LWR）
运行方式：python code/day02_linear_regression_full.py
"""
import numpy as np


def add_intercept(X):
    """在特征矩阵 X 最左侧拼上一列全 1 虚拟特征 x_0 = 1: (n, d) -> (n, d+1)"""
    ones_col = np.ones((X.shape[0], 1), dtype=np.float64)
    return np.hstack([ones_col, X])


def standardize(X, mean=None, std=None):
    """Z-score 标准化；验证/测试集必须传入训练集的 mean 和 std，严防数据泄漏"""
    if mean is None:
        mean = np.mean(X, axis=0, keepdims=True)         # (n, d) -> (1, d)
    if std is None:
        std = np.std(X, axis=0, keepdims=True)           # (n, d) -> (1, d)
        std = np.where(std < 1e-12, 1.0, std)            # 防常数列除以 0
    return (X - mean) / std, mean, std


def fit_normal_equation(X_aug, y, reg_lambda=0.0):
    """正规方程解析求解: 支持岭回归 (>0，放过截距项) 与 SVD 伪逆防奇异 (==0)"""
    assert y.ndim == 2 and y.shape[1] == 1, "确保 y 为二维列向量 (n, 1)"
    d_plus_1 = X_aug.shape[1]
    if reg_lambda > 0.0:
        I_reg = np.eye(d_plus_1, dtype=np.float64)       # (d+1, d+1) 单位阵
        I_reg[0, 0] = 0.0                                # 工程规范: 不惩罚截距 theta_0
        A = X_aug.T @ X_aug + reg_lambda * I_reg         # 严格对称正定 (d+1, d+1)
        b = X_aug.T @ y                                  # (d+1, 1)
        return np.linalg.solve(A, b)                     # 优于显式 inv(A) @ b
    return np.linalg.pinv(X_aug) @ y                     # SVD 伪逆自动返回最小范数解


def fit_minibatch_sgd(X_aug, y, lr=0.05, epochs=120, batch_size=16, seed=42):
    """统一梯度下降求解器: batch_size=n 即 BGD; batch_size=1 即纯 SGD"""
    assert y.ndim == 2 and y.shape[1] == 1, "确保 y 为二维列向量 (n, 1)"
    rng = np.random.default_rng(seed)
    n, d_plus_1 = X_aug.shape
    theta = np.zeros((d_plus_1, 1), dtype=np.float64)
    loss_history = []
    for _ in range(epochs):
        indices = rng.permutation(n)
        for start in range(0, n, batch_size):
            idx = indices[start : start + batch_size]
            X_b, y_b = X_aug[idx], y[idx]                # (B, d+1) 与 (B, 1)
            err = X_b @ theta - y_b                      # 当前小批残差 (B, 1)
            grad = (X_b.T @ err) / X_b.shape[0]          # 小批平均梯度 (d+1, 1)
            theta = theta - lr * grad
        full_err = X_aug @ theta - y
        loss_history.append(0.5 * float(np.mean(full_err ** 2)))
    return theta, loss_history


def predict_lwr(X_train_aug, y_train, x_query_aug, tau=0.4):
    """局部加权线性回归 (LWR): 针对单个查询点 x_query_aug (1, d+1) 现场加权求解"""
    diff = X_train_aug[:, 1:] - x_query_aug[:, 1:]       # 忽略截距列求特征差 (n, d)
    dist_sq = np.sum(diff ** 2, axis=1, keepdims=True)   # 欧氏距离平方 (n, 1)
    w = np.exp(-dist_sq / (2.0 * tau ** 2))              # 钟形衰减权重 (n, 1)
    # 使用广播 X_train_aug * w 替代构造 (n, n) 对角阵 W，内存从 O(n^2) 降至 O(nd)
    A = X_train_aug.T @ (X_train_aug * w)                # (d+1, d+1)
    b = X_train_aug.T @ (y_train * w)                    # (d+1, 1)
    theta_local = np.linalg.pinv(A) @ b                  # 防极小 tau 导致局部奇异
    return float((x_query_aug @ theta_local).item())


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    n = 200
    area = rng.uniform(50, 200, size=(n, 1))
    rooms = rng.integers(1, 6, size=(n, 1)).astype(np.float64)
    X_raw = np.hstack([area, rooms])
    y = 30.0 + 2.5 * area + 18.0 * rooms + rng.normal(0, 14.0, size=(n, 1))

    X_std, mean_tr, std_tr = standardize(X_raw)
    X_aug = add_intercept(X_std)

    th_ne = fit_normal_equation(X_aug, y, reg_lambda=0.0)
    th_bgd, hist_bgd = fit_minibatch_sgd(X_aug, y, lr=0.1, epochs=150, batch_size=n)
    residual = y - X_aug @ th_ne

    print(f"正规方程与 BGD 参数最大绝对差: {np.max(np.abs(th_ne - th_bgd)):.2e}")
    print(f"几何正交性检验 ||X^T e||_2   : {np.linalg.norm(X_aug.T @ residual):.2e}")

    # 非线性正弦曲线 LWR vs 全局 OLS 对比
    x_sin = np.linspace(0, 6, 80).reshape(-1, 1)
    y_sin = np.sin(x_sin) + rng.normal(0, 0.12, size=(80, 1))
    X_sin_aug = add_intercept(x_sin)
    th_ols_sin = fit_normal_equation(X_sin_aug, y_sin)
    mse_ols = float(np.mean((X_sin_aug @ th_ols_sin - y_sin) ** 2))
    preds_lwr = np.array([[predict_lwr(X_sin_aug, y_sin, X_sin_aug[i : i + 1], tau=0.4)] for i in range(80)])
    mse_lwr = float(np.mean((preds_lwr - y_sin) ** 2))
    print(f"正弦非线性拟合 MSE | 全局 OLS = {mse_ols:.4f} vs LWR(tau=0.4) = {mse_lwr:.4f}")
