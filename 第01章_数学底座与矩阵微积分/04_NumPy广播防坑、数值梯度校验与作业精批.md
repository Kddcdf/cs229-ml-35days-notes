<div align="center">

[← 上一节：01.3 标量求导法则与迹技巧](03_标量求导形状不变法则与迹技巧全推导.md) · [本章目录](README.md) · [下一章：第 02 章 线性回归 →](../第02章_线性回归与概率统计起源/)

# 01.4 NumPy 广播防坑、数值梯度校验与作业精批

**所属章节**：第 01 章 数学底座与矩阵微积分 · **配套源码**：[`code/ch01_matrix_calculus_gradcheck.py`](../code/ch01_matrix_calculus_gradcheck.py)

</div>

---

## 一、 工程防坑一：`NumPy` 广播机制的静默膨胀灾难

写向量化机器学习代码时，最隐蔽的 Bug 往往不会抛出语法异常，而是**一维数组 `(n,)` 与二维列向量 `(n, 1)` 混算时触发双向广播，静默膨胀为 `(n, n)` 方阵**。`NumPy` 广播严格执行以下两步规则：

1. **右对齐、左补 1**：把两个数组的 `Shape` 靠右对齐；维度较少的一方在最左侧自动补 `1`，直到双方维度个数一致。
2. **长度为 1 自动拉伸**：从右向左逐位比对，只要该维长度相等或其中一方为 `1` 即合法，并将长度为 `1` 的维度复制拉伸至与另一方等长。

<p align="center">
  <img src="../assets/figures/ch01_broadcasting_trap_diagram.png" width="92%" alt="NumPy广播机制隐形膨胀陷阱与防呆规范对比图" />
  <br/>
  <sub><b>图 1.3</b>：一维标签 <code>(100,)</code> 与二维预测 <code>(100, 1)</code> 相减引发的 <code>(100, 100)</code> 方阵静默膨胀灾难与标准防呆规范</sub>
</p>

因此从第一天起务必养成两条编码铁律：**数据入口处一律执行 `y = y.reshape(-1, 1)` 锁死二维列向量；聚合求均值或求和时顺手写上 `keepdims=True` 保住二维外框**。

---

## 二、 工程防坑二：中心差分数值梯度校验与双精度浮点数 U 型误差

手推完复杂的矩阵梯度后，工程上必须用**中心差分数值梯度**（Gradient Check）做交叉核验。将光滑标量函数在 $`\theta_k \pm \epsilon`$ 处分别作三阶泰勒展开并相减除以 $`2\epsilon`$，偶次二阶项 $`\frac{1}{2}f''(\theta_k)\epsilon^2`$ 恰好完全抵消：

$$
\frac{f(\theta_k + \epsilon) - f(\theta_k - \epsilon)}{2\epsilon} = f'(\theta_k) + \frac{1}{6}f'''(\theta_k)\epsilon^2 + O(\epsilon^4)
$$

相比于单侧前向差分 $`O(\epsilon)`$，中心差分将数学**截断误差**（Truncation Error）大幅压低到了 $`O(\epsilon^2)`$。

> [!WARNING]
> **【面试高频追问：为什么步长 $`\epsilon`$ 不是越小越准，总误差反而呈 U 型曲线？】**  
> 回看 01.2 节**图 1.2 右栏**实测双对数曲线：计算机 64 位双精度浮点数（`float64`）尾数仅能保留约 $`15 \sim 17`$ 位十进制有效数字（机器精度 $`\epsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}`$）。当 $`\epsilon`$ 缩小至 $`10^{-13}`$ 以下时，$`f(\theta_k + \epsilon)`$ 与 $`f(\theta_k - \epsilon)`$ 的高位数字几乎完全相同，相减瞬间发生**有效数字灾难性抵消（Catastrophic Cancellation）**，仅剩末尾随机舍入噪声，再除以极小的 $`2\epsilon`$ 便产生量级为 $`O(\epsilon_{\mathrm{mach}} / \epsilon)`$ 的剧烈**舍入误差（Rounding Error）**。  
> 总误差 $`E(\epsilon) \approx C_1 \epsilon^2 + C_2 \epsilon_{\mathrm{mach}} / \epsilon`$ 在两股力量拔河下形成 U 型谷底，对 $`\epsilon`$ 求导立得最佳甜蜜点落在 $`\epsilon^{\ast} \approx (\epsilon_{\mathrm{mach}})^{1/3} \approx 10^{-6}`$。同时注意：对含 $`P`$ 个参数的神经网络，中心差分每步需做 $`2P`$ 次完整前向传播（亿级参数慢上亿倍，且在现代大模型 `bf16 / fp16` 低精度下差分完全失真），故**仅用于小规模单元测试校验，绝不可替代反向传播训练网络**。

---

## 三、 零门槛保姆级手撕代码与逐函数词典

> [!NOTE]
> **【本章代码核心函数与维度词典】**
> - `np.zeros_like(W, dtype=np.float64)`：按矩阵 `W` 的形状新建全 `0.0` 的双精度梯度容器。
> - `W.astype(np.float64).copy()`：深拷贝参数副本，避免在双重循环微扰 `+/- eps` 时篡改外部传入的原权重。
> - `np.sum(E, axis=0, keepdims=True)`：沿第 `0` 维（跨样本竖直方向）把残差矩阵 `(n, k)` 求和压成 1 行，并用 `keepdims=True` 保住二维形状 `(1, k)`，与偏置 `b` 精确匹配。
> - `np.linalg.norm(M)`：计算矩阵所有元素平方和开根号（Frobenius 范数 $`\lVert M \rVert_F`$），用于度量解析梯度与数值梯度的相对偏差。

完整脚本位于 [`code/ch01_matrix_calculus_gradcheck.py`](../code/ch01_matrix_calculus_gradcheck.py)：

```python
import numpy as np


def numerical_grad_2d(loss_func, W, eps=1e-6):
    """中心差分数值梯度计算器：输入标量损失函数与二维矩阵 W，返回同形状数值梯度。"""
    grad = np.zeros_like(W, dtype=np.float64)
    W_copy = W.astype(np.float64).copy()
    rows, cols = W_copy.shape

    for i in range(rows):
        for j in range(cols):
            old_val = W_copy[i, j]
            W_copy[i, j] = old_val + eps
            loss_plus = loss_func(W_copy)
            W_copy[i, j] = old_val - eps
            loss_minus = loss_func(W_copy)
            W_copy[i, j] = old_val
            grad[i, j] = (loss_plus - loss_minus) / (2.0 * eps)
    return grad


def check_error(grad_analytic, grad_numeric):
    """计算相对 Frobenius 范数误差（低于 1e-8 即证明解析求导与代码实现完全无误）。"""
    diff = np.linalg.norm(grad_analytic - grad_numeric)
    denom = max(1e-12, np.linalg.norm(grad_analytic) + np.linalg.norm(grad_numeric))
    return diff / denom
```

---

## 四、 Day 01 随堂分层作业、手写答卷归档与错因精批

### 4.1 随堂检验原题

1. **直觉与费曼复述题**：(a) 从几何角度解释为何对称正定阵 $`A \succ 0`$ 保证二次型 $`\frac{1}{2}\theta^\top A \theta`$ 存在唯一全局最低点，而半正定阵会出现什么现象；(b) 在椭圆等高线上，为何负梯度每步局部最陡却往往不直指碗底，何时才会直指碗底。
2. **核心公式无跳步推导题**：求岭回归目标 $`J_\lambda(\theta) = \frac{1}{2}\lVert X\theta - y \rVert_2^2 + \frac{\lambda}{2}\lVert \theta \rVert_2^2`$（$`\lambda > 0`$）的一阶梯度与海森矩阵，并证明即便 $`n < d`$ 导致 $`X^\top X`$ 奇异不可逆，岭回归海森矩阵仍严格正定可逆。
3. **矩阵梯度与广播排错题**：(a) 对带偏置的多输出损失 $`L(W, b) = \frac{1}{2n}\lVert XW + \mathbf{1}_n b - Y \rVert_F^2`$ 推导 $`\nabla_W L`$ 与 $`\nabla_b L`$ 并标明 `Shape`；(b) 指出 `X:(100,5)`、`theta:(5,1)`、`y:(100,)` 时 `err = X @ theta - y` 的隐藏 Bug。
4. **面试场景追问**：解释 `float64` 中心差分误差随 $`\epsilon`$ 缩小呈 U 型曲线的原因，以及为何不能用数值梯度替代反向传播训练深度网络。

### 4.2 手写答卷归档与错因诊断

<p align="center">
  <img src="../assets/homework/day01_answer.jpg" width="54%" alt="Day 01 学员手写答卷原图" />
  <br/>
  <sub><b>图 1.4</b>：Day 01 随堂习题手写答卷归档</sub>
</p>

> [!CAUTION]
> **【答卷错因精准诊断与防遗忘记录】**
> 1. **矩阵迹展开防漏项习惯**：第 3(a) 题展开交叉项时将 $`2(\mathbf{1}_n b - Y)^\top X W`$ 漏写了中间的因子 $`X`$，导致求导结果变成 $`(d, k)`$ 与 $`(n, k)`$ 两个不同维度矩阵相加。切记每写完一行矩阵导数立刻用“形状不变铁律”核验两边 `Shape`。
> 2. **广播右对齐补维盲区**：第 3(b) 题未能识别 `(100, 1) - (100,)` 会把一维 `y` 左补 `1` 变成 `(1, 100)` 进而双向拉伸成 `(100, 100)` 方阵，须用 `y = y.reshape(-1, 1)` 根治。
> 3. **特征值维度与术语细节**：第 2 题用谱分解 $`U(\Lambda + \lambda I)U^\top`$ 证正定非常漂亮，但注意海森矩阵 $`X^\top X + \lambda I \in \mathbb{R}^{d \times d}`$ 共有 $`d`$ 个特征值（下标到 $`d`$ 而非 $`n`$），且开口向上的碗统一称为**严格凸函数**。

<details>
<summary><b>点击展开：Day 01 第 2–3 题标准零跳步推导与代码答案</b></summary>

<br/>

- **第 2 题标准证法**：一阶梯度 $`\nabla_\theta J_\lambda(\theta) = (X^\top X + \lambda I)\theta - X^\top y`$，海森矩阵 $`H_\lambda = X^\top X + \lambda I`$。任取非零向量 $`v \in \mathbb{R}^d`$，二次型 $`v^\top H_\lambda v = \lVert Xv \rVert_2^2 + \lambda \lVert v \rVert_2^2 > 0`$（第一项非负，第二项因 $`\lambda > 0, v \neq \mathbf{0}`$ 严格大于零），故 $`H_\lambda \succ 0`$ 必严格正定可逆。
- **第 3(a) 题标准 3 行代码**：

```python
E = X @ W + b - Y                              # 残差矩阵, Shape: (n, k)
grad_W = (X.T @ E) / n                         # 权重梯度, Shape: (d, k)
grad_b = np.sum(E, axis=0, keepdims=True) / n  # 偏置梯度, Shape: (1, k)
```

</details>

---

<div align="center">

[← 上一节：01.3 标量求导法则与迹技巧](03_标量求导形状不变法则与迹技巧全推导.md) · [本章目录](README.md) · [下一章：第 02 章 线性回归 →](../第02章_线性回归与概率统计起源/)

</div>
