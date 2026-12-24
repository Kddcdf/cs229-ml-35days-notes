"""
Day 04 极简保姆级手撕代码：防溢出多分类 Softmax + 交叉熵、O(N log N) 秩和法手撕 AUC、搜广推 GAUC 与负采样校准
运行方式：python code/day04_softmax_glm_and_auc.py
"""
import numpy as np


def add_intercept(X):
    """在特征矩阵 X 左侧拼接一列全 1 截距列：输入 (n, d) -> 输出 (n, d+1)。"""
    n = X.shape[0]
    return np.hstack([np.ones((n, 1), dtype=np.float64), X])


def softmax_stable(logits):
    """
    利用平移不变性（Max-Shift）实现绝对防上溢的批量 Softmax。
    参数:
        logits: 线性打分矩阵，Shape = (n, k)，n 为样本数，k 为类别数
    返回:
        probs:  预测类别概率矩阵，Shape = (n, k)，每行元素非负且和恒为 1
    """
    logits = np.asarray(logits, dtype=np.float64)

    # axis=1 表示沿“每一行内部跨 k 个类别”求最大值；
    # keepdims=True 保持二维形状 (n, 1)，否则退化为一维 (n,) 后无法与 (n, k) 按行广播相减
    row_max = np.max(logits, axis=1, keepdims=True)  # Shape: (n, 1)

    # 平移后所有元素 <= 0，因此 np.exp(shifted) 严格落在 (0, 1] 内，彻底杜绝 exp(1000) 上溢为 inf
    shifted = logits - row_max                       # Shape: (n, k)
    exp_vals = np.exp(shifted)                       # Shape: (n, k)

    # 每行至少有一个最大值平移后为 0（对应 exp(0) = 1），故分母 >= 1.0，绝不会除以 0
    row_sum = np.sum(exp_vals, axis=1, keepdims=True)  # Shape: (n, 1)
    return exp_vals / row_sum                        # Shape: (n, k)


def softmax_ce_loss_and_grad(X_aug, y_idx, Theta, reg_lambda=0.0):
    """
    基于 Log-Sum-Exp 技巧计算多分类交叉熵损失与解析梯度（避免先算概率下溢为 0 再取 log 报 -inf/nan）。
    参数:
        X_aug:      拼接截距列后的特征矩阵，Shape = (n, d+1)
        y_idx:      整型真实类别索引（取值 0 ~ k-1），Shape = (n,)
        Theta:      参数矩阵（每列对应一个类别的权重向量），Shape = (d+1, k)
        reg_lambda: L2 正则系数（遵循工业规范：不惩罚第 0 行截距参数 Theta[0, :]）
    返回:
        loss:       标量总损失 float
        grad:       与 Theta 同形状的解析梯度矩阵，Shape = (d+1, k)
    """
    n, d_aug = X_aug.shape
    k = Theta.shape[1]

    # 1. 前向计算线性打分矩阵 T = X_aug @ Theta
    logits = X_aug @ Theta                                           # Shape: (n, k)

    # 2. 用 Log-Sum-Exp 直接在对数域求 log(phi_j) = t_j - (m + log(sum(exp(t - m))))
    row_max = np.max(logits, axis=1, keepdims=True)                  # Shape: (n, 1)
    shifted = logits - row_max                                       # Shape: (n, k)
    log_sum_exp = row_max + np.log(np.sum(np.exp(shifted), axis=1, keepdims=True))  # Shape: (n, 1)
    log_probs = logits - log_sum_exp                                 # Shape: (n, k)

    # 3. 高级整数索引：对第 i 行精准取出真实类别 y_idx[i] 对应的对数概率 log_probs[i, y_idx[i]]
    true_class_log_probs = log_probs[np.arange(n), y_idx]            # Shape: (n,)
    data_loss = -float(np.mean(true_class_log_probs))

    # L2 正则只惩罚非截距特征权重 Theta[1:, :]
    reg_loss = 0.5 * reg_lambda * float(np.sum(Theta[1:, :] ** 2))
    loss = data_loss + reg_loss

    # 4. 构造独热标签矩阵 Y_onehot，并用矩阵乘法一步算出解析梯度 X^T (P - Y) / n
    probs = np.exp(log_probs)                                        # Shape: (n, k)
    Y_onehot = np.zeros((n, k), dtype=np.float64)                    # Shape: (n, k)
    Y_onehot[np.arange(n), y_idx] = 1.0

    I_reg = np.eye(d_aug, dtype=np.float64)
    I_reg[0, 0] = 0.0                                                # 左上角置 0 保护截距行
    grad = (X_aug.T @ (probs - Y_onehot)) / n + reg_lambda * (I_reg @ Theta)  # Shape: (d+1, k)
    return loss, grad


def fit_softmax_gd(X_aug, y_idx, num_classes, lr=0.5, epochs=400, reg_lambda=1e-2):
    """批量梯度下降训练多分类 Softmax 回归模型。"""
    d_aug = X_aug.shape[1]
    Theta = np.zeros((d_aug, num_classes), dtype=np.float64)
    loss_history = []

    for _ in range(epochs):
        loss, grad = softmax_ce_loss_and_grad(X_aug, y_idx, Theta, reg_lambda)
        Theta = Theta - lr * grad
        loss_history.append(loss)

    return Theta, loss_history


def compute_auc_rank_sum(y_true, y_score):
    """
    算法岗一面必考手撕题：O(N log N) 秩和法（Mann-Whitney U）精确计算 ROC-AUC（含预测分并列平均秩处理）。
    参数:
        y_true:  真实二元标签（仅含 0 或 1），Shape = (N,)
        y_score: 模型输出的连续打分或预测概率，Shape = (N,)
    返回:
        auc:     标量 float（若全为正样本或全为负样本则返回 None，供 GAUC 跳过无效用户）
    """
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    n_total = len(y_true)

    m_pos = int(np.sum(y_true == 1.0))
    n_neg = n_total - m_pos
    if m_pos == 0 or n_neg == 0:
        return None

    # 1. 按预测打分从小到大升序排列，获取排序后的下标序列（耗时 O(N log N)）
    order = np.argsort(y_score, kind="mergesort")                    # Shape: (N,)
    sorted_scores = y_score[order]                                   # Shape: (N,)
    sorted_labels = y_true[order]                                    # Shape: (N,)

    # 2. 双指针扫描赋予 1 ~ N 的秩次（Rank）：若连续若干样本打分相同，统一赋它们的平均秩次
    #    例如第 3、4 名分数相同，则两者秩次均为 (3 + 4) / 2 = 3.5（等价于正负样本打平时计 0.5 分）
    ranks = np.empty(n_total, dtype=np.float64)                      # Shape: (N,)
    left = 0
    while left < n_total:
        right = left + 1
        while right < n_total and sorted_scores[right] == sorted_scores[left]:
            right += 1
        # 区间 [left, right) 对应的 1-based 名次范围是 (left + 1) 到 right
        avg_rank = 0.5 * ((left + 1) + right)
        ranks[left:right] = avg_rank
        left = right

    # 3. 累加所有真实正样本的秩次，代入公式 (sum_pos_ranks - M*(M+1)/2) / (M * N_neg)
    pos_rank_sum = float(np.sum(ranks[sorted_labels == 1.0]))
    auc = (pos_rank_sum - m_pos * (m_pos + 1) / 2.0) / (m_pos * n_neg)
    return float(auc)


def compute_auc_pairwise_bruteforce(y_true, y_score):
    """基于成对概率物理定义 P(s+ > s-) + 0.5 * P(s+ == s-) 的 O(M * N_neg) 暴力基准，仅用于单元测试对拍。"""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    pos_scores = y_score[y_true == 1.0]
    neg_scores = y_score[y_true == 0.0]

    # 利用二维广播 (M, 1) 与 (1, N_neg) 比较每一对正负样本得分
    diff = pos_scores[:, None] - neg_scores[None, :]                 # Shape: (M, N_neg)
    wins = np.sum(diff > 0.0) + 0.5 * np.sum(diff == 0.0)
    return float(wins / (len(pos_scores) * len(neg_scores)))


def compute_gauc(user_ids, y_true, y_score):
    """搜广推核心指标 GAUC：按曝光数加权汇总各有效用户的组内 AUC，消除跨用户活跃度辛普森悖论。"""
    user_ids = np.asarray(user_ids)
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    weighted_auc_sum = 0.0
    weight_sum = 0.0
    for uid in np.unique(user_ids):
        mask = user_ids == uid
        u_auc = compute_auc_rank_sum(y_true[mask], y_score[mask])
        if u_auc is not None:  # 自动跳过曝光全点击或全未点击的无法排序用户
            w = float(np.sum(mask))
            weighted_auc_sum += w * u_auc
            weight_sum += w

    return weighted_auc_sum / weight_sum if weight_sum > 0.0 else 0.0


def calibrate_downsampled_prob(p_train, neg_keep_rate):
    """负样本下采样（保留比例 r = neg_keep_rate）后的线上真实概率校准公式。"""
    p_train = np.asarray(p_train, dtype=np.float64)
    return p_train / (p_train + (1.0 - p_train) / neg_keep_rate)


if __name__ == "__main__":
    print("=== 实验 1：极端大打分下的防溢出 Softmax 与交叉熵数值梯度校验 ===")
    extreme_logits = np.array([[1000.0, 999.0, 995.0], [-1000.0, -998.0, -1002.0]])
    probs_ext = softmax_stable(extreme_logits)
    print("极端输入 ±1000 下的 Softmax 输出概率（零溢出、每行和严格为 1）:")
    print(np.round(probs_ext, 6))

    rng = np.random.default_rng(2026)
    X_demo = add_intercept(rng.normal(size=(40, 3)))
    y_demo = rng.integers(0, 4, size=(40,))
    Theta_demo = rng.normal(scale=0.5, size=(4, 4))
    _, grad_analytic = softmax_ce_loss_and_grad(X_demo, y_demo, Theta_demo, reg_lambda=0.05)

    eps = 1e-6
    grad_num = np.zeros_like(Theta_demo)
    for r in range(Theta_demo.shape[0]):
        for c in range(Theta_demo.shape[1]):
            old = Theta_demo[r, c]
            Theta_demo[r, c] = old + eps
            lp, _ = softmax_ce_loss_and_grad(X_demo, y_demo, Theta_demo, reg_lambda=0.05)
            Theta_demo[r, c] = old - eps
            lm, _ = softmax_ce_loss_and_grad(X_demo, y_demo, Theta_demo, reg_lambda=0.05)
            Theta_demo[r, c] = old
            grad_num[r, c] = (lp - lm) / (2.0 * eps)

    rel_err = np.linalg.norm(grad_analytic - grad_num) / (np.linalg.norm(grad_analytic) + np.linalg.norm(grad_num))
    print(f"多分类交叉熵解析梯度 vs 中心差分数值梯度相对误差: {rel_err:.3e}")

    print("\n=== 实验 2：三分类二维合成数据集 Softmax 回归训练测试 ===")
    X_c0 = rng.normal(loc=[-1.6, -1.0], scale=0.65, size=(80, 2))
    X_c1 = rng.normal(loc=[1.6, -1.0], scale=0.65, size=(80, 2))
    X_c2 = rng.normal(loc=[0.0, 1.7], scale=0.65, size=(80, 2))
    X_3c = add_intercept(np.vstack([X_c0, X_c1, X_c2]))
    y_3c = np.array([0] * 80 + [1] * 80 + [2] * 80)
    Theta_fit, losses = fit_softmax_gd(X_3c, y_3c, num_classes=3, lr=0.5, epochs=300, reg_lambda=1e-2)
    preds = np.argmax(softmax_stable(X_3c @ Theta_fit), axis=1)
    print(f"初始损失 = {losses[0]:.4f} -> 终态损失 = {losses[-1]:.4f} | 三分类准确率 = {np.mean(preds == y_3c) * 100:.2f}%")

    print("\n=== 实验 3：O(N log N) 秩和法手撕 AUC（含并列打分）与暴力成对定义精确对拍 ===")
    y_test = np.array([0, 1, 0, 1, 1, 0, 1, 0])
    s_test = np.array([0.12, 0.35, 0.35, 0.80, 0.60, 0.60, 0.92, 0.25])  # 含两处正负并列分 0.35 与 0.60
    auc_fast = compute_auc_rank_sum(y_test, s_test)
    auc_brute = compute_auc_pairwise_bruteforce(y_test, s_test)
    print(f"O(N log N) 秩和法 AUC = {auc_fast:.6f} | 成对物理定义暴力法 AUC = {auc_brute:.6f} | 差值 = {abs(auc_fast - auc_brute):.1e}")

    print("\n=== 实验 4：搜广推跨用户偏差（Global AUC 虚高 vs GAUC 真实暴露）与负采样校准 ===")
    # 用户 A 整体预测分偏高（0.82 < 0.88 排反），用户 B 整体预测分偏低（0.11 < 0.16 排反）
    u_ids = np.array(["UserA", "UserA", "UserB", "UserB"])
    u_y = np.array([1, 0, 1, 0])
    u_s = np.array([0.82, 0.88, 0.11, 0.16])
    print(f"每位用户内部完全排反时：全局混合 AUC = {compute_auc_rank_sum(u_y, u_s):.4f}（严重虚高） | 分用户 GAUC = {compute_gauc(u_ids, u_y, u_s):.4f}（精准识破）")

    true_ctr = 0.01
    r_keep = 0.10
    p_subsampled = (true_ctr) / (true_ctr + (1.0 - true_ctr) * r_keep)
    p_recovered = calibrate_downsampled_prob(p_subsampled, neg_keep_rate=r_keep)
    print(f"真实 CTR = {true_ctr:.4f} -> 10% 负样本下采样后模型学得均值 = {p_subsampled:.4f} -> 公式校准还原值 = {p_recovered:.4f}")
