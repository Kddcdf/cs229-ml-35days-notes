"""
Day 03 极简保姆级手撕代码：逻辑回归（BGD vs 二阶牛顿法）与感知机在线学习算法
运行方式：python code/day03_logistic_newton_perceptron.py
"""
import numpy as np


def add_intercept(X):
    """在特征矩阵 X 的最左侧拼接一列全 1，用于吸收截距项 theta_0。"""
    n = X.shape[0]
    ones = np.ones((n, 1), dtype=np.float64)
    return np.hstack([ones, X])  # shape: (n, d + 1)


def standardize(X, mean=None, std=None):
    """按列做 Z-score 标准化；验证/测试集必须复用训练集的 mean 和 std。"""
    if mean is None:
        mean = np.mean(X, axis=0, keepdims=True)  # shape: (1, d)
    if std is None:
        std = np.std(X, axis=0, keepdims=True) + 1e-8  # 防止除以 0
    X_std = (X - mean) / std
    return X_std, mean, std


def sigmoid(z):
    """数值稳定的 Sigmoid 函数，避免极端大负数导致 exp(-z) 浮点上溢。"""
    z = np.asarray(z, dtype=np.float64)
    out = np.zeros_like(z)
    pos_mask = z >= 0.0
    neg_mask = ~pos_mask

    # 当 z >= 0 时，-z <= 0，exp(-z) 落在 (0, 1] 之间，绝对不会溢出
    out[pos_mask] = 1.0 / (1.0 + np.exp(-z[pos_mask]))

    # 当 z < 0 时，分子分母同乘 exp(z)，此时 z < 0，exp(z) 落在 (0, 1) 之间
    exp_z = np.exp(z[neg_mask])
    out[neg_mask] = exp_z / (1.0 + exp_z)
    return out


def bce_loss(X_aug, y, theta, reg_lambda=0.0):
    """数值稳定的平均二元交叉熵损失（可选 L2 正则，不惩罚截距项 theta_0）。"""
    z = X_aug @ theta  # Logit 线性打分，shape: (n, 1)

    # 等价恒等式：y*log(1+e^-z) + (1-y)*log(1+e^z) = max(z, 0) - z*y + log(1 + e^-|z|)
    per_sample_loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
    data_loss = float(np.mean(per_sample_loss))

    # L2 正则项仅作用于权重 theta[1:]，放过截距项 theta[0]
    reg_loss = 0.5 * reg_lambda * float(np.sum(theta[1:] ** 2))
    return data_loss + reg_loss


def fit_logistic_gd(X_aug, y, lr=0.2, epochs=500, reg_lambda=0.0):
    """一阶批量梯度下降（BGD）求解逻辑回归（最小化负对数似然）。"""
    n, d_aug = X_aug.shape
    theta = np.zeros((d_aug, 1), dtype=np.float64)

    # 构造正则指示矩阵，左上角置 0 表示不惩罚截距项 theta_0
    I_reg = np.eye(d_aug, dtype=np.float64)
    I_reg[0, 0] = 0.0

    loss_history = []
    grad_norm_history = []

    for _ in range(epochs):
        p = sigmoid(X_aug @ theta)  # 预测正类概率，shape: (n, 1)
        grad = (X_aug.T @ (p - y)) / n + reg_lambda * (I_reg @ theta)  # shape: (d+1, 1)
        theta = theta - lr * grad

        loss_history.append(bce_loss(X_aug, y, theta, reg_lambda))
        grad_norm_history.append(float(np.linalg.norm(grad)))

    return theta, loss_history, grad_norm_history


def fit_logistic_newton(X_aug, y, max_iter=20, tol=1e-10, reg_lambda=1e-2):
    """二阶牛顿法（Newton-Raphson / Fisher Scoring）求解逻辑回归。"""
    n, d_aug = X_aug.shape
    theta = np.zeros((d_aug, 1), dtype=np.float64)

    I_reg = np.eye(d_aug, dtype=np.float64)
    I_reg[0, 0] = 0.0

    loss_history = []
    grad_norm_history = []

    for _ in range(max_iter):
        p = sigmoid(X_aug @ theta)  # shape: (n, 1)
        grad = (X_aug.T @ (p - y)) / n + reg_lambda * (I_reg @ theta)  # shape: (d+1, 1)
        grad_norm = float(np.linalg.norm(grad))
        loss_history.append(bce_loss(X_aug, y, theta, reg_lambda))
        grad_norm_history.append(grad_norm)

        if grad_norm < tol:
            break

        # 每个样本的局部二阶曲率权重 w_i = p_i * (1 - p_i)，shape: (n, 1)
        w = p * (1.0 - p)

        # 利用广播 (X_aug * w) 逐行缩放 X_aug，数学上完全等价于 (X^T @ D @ X) / n
        # 这样避免了构造 n x n 的巨型对角矩阵 D，将额外内存从 O(n^2) 降至 O(nd)
        H = (X_aug.T @ (X_aug * w)) / n + reg_lambda * I_reg  # shape: (d+1, d+1)

        # 用线性方程求解器解 H @ step = grad，等价于 step = H^{-1} @ grad，数值更稳定
        step = np.linalg.solve(H, grad)  # shape: (d+1, 1)
        theta = theta - step

    return theta, loss_history, grad_norm_history


def fit_perceptron(X_aug, y, lr=0.1, epochs=30):
    """经典感知机在线学习算法（硬阈值阶跃激活函数 g(z) = I[z >= 0]）。"""
    n, d_aug = X_aug.shape
    theta = np.zeros((d_aug, 1), dtype=np.float64)
    mistakes_per_epoch = []

    for _ in range(epochs):
        mistakes = 0
        for i in range(n):
            x_i = X_aug[i : i + 1].T  # 取出第 i 条样本列向量，shape: (d+1, 1)
            score = float((theta.T @ x_i).item())
            y_hat = 1.0 if score >= 0.0 else 0.0
            error = float(y[i, 0]) - y_hat  # 只能取 0、+1 或 -1

            if error == 1.0 or error == -1.0:
                theta = theta + lr * error * x_i
                mistakes += 1

        mistakes_per_epoch.append(mistakes)
        if mistakes == 0:
            break

    return theta, mistakes_per_epoch


if __name__ == "__main__":
    print("=== 实验 1：极端离群正样本对线性回归与逻辑回归的破坏力对比 ===")
    x_1d = np.array([[1.0], [1.5], [2.0], [2.5], [3.5], [4.0], [4.5], [5.0], [50.0]])
    y_1d = np.array([[0.0], [0.0], [0.0], [0.0], [1.0], [1.0], [1.0], [1.0], [1.0]])
    X_1d_aug = add_intercept(x_1d)

    theta_ols = np.linalg.solve(X_1d_aug.T @ X_1d_aug, X_1d_aug.T @ y_1d)
    ols_threshold = (0.5 - float(theta_ols[0, 0])) / float(theta_ols[1, 0])
    ols_acc = float(np.mean((X_1d_aug @ theta_ols >= 0.5) == y_1d))

    theta_lr_1d, _, _ = fit_logistic_newton(X_1d_aug, y_1d, max_iter=30, reg_lambda=1e-4)
    lr_threshold = -float(theta_lr_1d[0, 0]) / float(theta_lr_1d[1, 0])
    lr_acc = float(np.mean((sigmoid(X_1d_aug @ theta_lr_1d) >= 0.5) == y_1d))

    print(f"真实分界区间在 x = 2.5 到 3.5 之间（存在极端恶性样本 x = 50.0）")
    print(f"线性回归 OLS 决策阈值 x = {ols_threshold:.3f} | 分类准确率 = {ols_acc * 100:.1f}%")
    print(f"逻辑回归 LR  决策阈值 x = {lr_threshold:.3f} | 分类准确率 = {lr_acc * 100:.1f}%")

    print("\n=== 实验 2：一阶梯度下降（BGD）与二阶牛顿法（Newton）收敛速度对比 ===")
    rng = np.random.default_rng(42)
    n_samples = 300
    X_raw = rng.normal(loc=0.0, scale=1.5, size=(n_samples, 2))
    X_raw[:, 1] *= 20.0
    true_logits = -0.5 + 1.8 * (X_raw[:, 0:1]) - 0.12 * (X_raw[:, 1:2])
    y_prob = sigmoid(true_logits)
    y_bin = (rng.uniform(0.0, 1.0, size=(n_samples, 1)) < y_prob).astype(np.float64)

    X_std, _, _ = standardize(X_raw)
    X_aug = add_intercept(X_std)
    reg = 1e-2

    theta_gd, loss_gd, gnorm_gd = fit_logistic_gd(X_aug, y_bin, lr=0.5, epochs=600, reg_lambda=reg)
    theta_nt, loss_nt, gnorm_nt = fit_logistic_newton(X_aug, y_bin, max_iter=20, tol=1e-12, reg_lambda=reg)

    max_param_diff = float(np.max(np.abs(theta_gd - theta_nt)))
    print(f"BGD    运行 {len(loss_gd)} 步 | 最终损失 = {loss_gd[-1]:.10f} | 梯度范数 = {gnorm_gd[-1]:.2e}")
    print(f"Newton 运行 {len(loss_nt) - 1} 步 | 最终损失 = {loss_nt[-1]:.10f} | 梯度范数 = {gnorm_nt[-1]:.2e}")
    print(f"两者求得参数最大绝对误差 = {max_param_diff:.2e}")
    print("牛顿法每步梯度范数演化（二次收敛）:", [f"{v:.2e}" for v in gnorm_nt])

    extreme_z = np.array([-1000.0, 0.0, 1000.0])
    print("极端 Logit 输入 [-1000, 0, 1000] 的 Sigmoid 输出:", sigmoid(extreme_z))

    print("\n=== 实验 3：线性可分数据上的感知机收敛 vs 无正则逻辑回归权重爆炸 ===")
    X_sep = np.vstack([
        rng.normal(loc=[0.8, 3.0], scale=0.40, size=(40, 2)),
        rng.normal(loc=[3.2, 1.0], scale=0.40, size=(40, 2)),
    ])
    y_sep = np.vstack([np.zeros((40, 1)), np.ones((40, 1))])
    perm = rng.permutation(len(y_sep))
    X_sep = X_sep[perm]
    y_sep = y_sep[perm]
    X_sep_aug = add_intercept(X_sep)

    theta_perc, mistakes = fit_perceptron(X_sep_aug, y_sep, lr=0.1, epochs=30)
    print(f"感知机各轮误分类次数: {mistakes}（第 {len(mistakes)} 轮完全收敛至 0 错）")

    for ep in [50, 500, 3000]:
        th_unreg, _, _ = fit_logistic_gd(X_sep_aug, y_sep, lr=0.5, epochs=ep, reg_lambda=0.0)
        th_reg, _, _ = fit_logistic_gd(X_sep_aug, y_sep, lr=0.5, epochs=ep, reg_lambda=0.05)
        print(
            f"迭代 {ep:4d} 步 | 无正则 ||theta||_2 = {np.linalg.norm(th_unreg):.3f} "
            f"| 加 L2 正则(0.05) ||theta||_2 = {np.linalg.norm(th_reg):.3f}"
        )
