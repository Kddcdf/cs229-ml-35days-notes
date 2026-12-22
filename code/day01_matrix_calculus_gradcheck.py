"""
Day 01 极简保姆级手撕代码：矩阵微积分解析梯度 vs 中心差分数值梯度校验
运行方式：python code/day01_matrix_calculus_gradcheck.py
"""
import numpy as np


def numerical_grad_2d(loss_func, W, eps=1e-6):
    """
    极简版中心差分数值梯度计算器（适用于任意二维矩阵或二维列向量）。
    loss_func : 函数，输入参数矩阵 W，返回单个实数标量损失值。
    W         : 待求导的二维 NumPy 数组，形状 (rows, cols)。
    eps       : 微小扰动步长，默认 1e-6（float64 双精度下的精度甜蜜点）。
    """
    grad = np.zeros_like(W, dtype=np.float64)    # 1. 创建与 W 同形状的全 0 矩阵存放梯度
    W_copy = W.astype(np.float64).copy()         # 2. 深拷贝一份，防止原地微扰破坏外部参数
    rows, cols = W_copy.shape                    # 3. 读取矩阵行数与列数

    # 4. 逐个格子分别做 +eps 与 -eps 微扰，套用中心差分公式 (f(x+e) - f(x-e)) / (2e)
    for i in range(rows):
        for j in range(cols):
            old_val = W_copy[i, j]

            W_copy[i, j] = old_val + eps
            loss_plus = loss_func(W_copy)

            W_copy[i, j] = old_val - eps
            loss_minus = loss_func(W_copy)

            W_copy[i, j] = old_val               # 恢复原值，保证下一个格子微扰时其余元素不变
            grad[i, j] = (loss_plus - loss_minus) / (2.0 * eps)

    return grad                                  # 返回形状严格等于 (rows, cols) 的梯度矩阵


def check_error(grad_analytic, grad_numeric):
    """计算解析梯度与数值梯度之间的相对 Frobenius 范数误差（低于 1e-8 即通过校验）。"""
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(1e-12, np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric))
    return diff / denom


if __name__ == "__main__":
    np.random.seed(42)
    n, d, k = 10, 4, 3                           # 10 条样本, 4 维特征, 3 维输出
    X = np.random.randn(n, d)                    # 设计矩阵 X，形状 (10, 4)
    W = np.random.randn(d, k)                    # 权重矩阵 W，形状 (4, 3)
    b = np.random.randn(1, k)                    # 偏置行向量 b，形状 (1, 3)
    Y = np.random.randn(n, k)                    # 真实标签矩阵 Y，形状 (10, 3)

    def mse_loss(W_cur, b_cur):
        """多输出均方误差损失：L(W, b) = 1/(2n) * ||X W + 1_n b - Y||_F^2"""
        pred = X @ W_cur + b_cur                 # (10,4)@(4,3) + (1,3)行广播 -> (10,3)
        err = pred - Y                           # 残差矩阵，形状 (10, 3)
        return 0.5 / n * float(np.sum(err ** 2))

    # 1. 手推解析梯度（严格满足“标量求导形状不变铁律”）
    E = X @ W + b - Y                            # 残差矩阵 E，形状 (10, 3)
    grad_W_ana = (X.T @ E) / n                   # (4, 10) @ (10, 3) -> 形状 (4, 3)
    grad_b_ana = np.sum(E, axis=0, keepdims=True) / n  # 按列求和保留二维 -> 形状 (1, 3)

    # 2. 中心差分数值梯度校验
    grad_W_num = numerical_grad_2d(lambda W_cur: mse_loss(W_cur, b), W)
    grad_b_num = numerical_grad_2d(lambda b_cur: mse_loss(W, b_cur), b)
    print(f"W 解析梯度 vs 数值梯度相对误差: {check_error(grad_W_ana, grad_W_num):.2e}")
    print(f"b 解析梯度 vs 数值梯度相对误差: {check_error(grad_b_ana, grad_b_num):.2e}")

    # 3. 验证非对称二次型 theta^T A theta 的梯度必为 (A + A^T) theta 而非 2 A theta
    theta = np.random.randn(d, 1)
    A = np.random.randn(d, d)                    # 随机矩阵通常非对称
    quad_loss = lambda th: float((th.T @ A @ th).item())
    grad_quad_num = numerical_grad_2d(quad_loss, theta)
    grad_quad_ok = (A + A.T) @ theta
    grad_quad_bad = 2.0 * (A @ theta)
    print(f"非对称二次型正确公式 (A+A^T)theta 相对误差: {check_error(grad_quad_ok, grad_quad_num):.2e}")
    print(f"非对称二次型误套对称公式 2A*theta 相对误差: {check_error(grad_quad_bad, grad_quad_num):.2e}")
