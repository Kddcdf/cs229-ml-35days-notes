<div align="center">

[← 上一节：03.1 Sigmoid 与对数几率](01_线性回归分类崩坏、Sigmoid与对数几率直觉.md) · [本章目录](README.md) · [下一节：03.3 硬阈值感知机几何对照 →](03_硬阈值感知机几何机制与收敛边界对照.md)

# 03.2 伯努利极大似然、交叉熵防溢出与 MSE 死锁

**所属章节**：第 03 章 二分类建模与二阶牛顿法

</div>

---

## 一、 伯努利极大似然导出二元交叉熵与防溢出恒等式

有了输出概率 $`h_\theta(x) \in (0, 1)`$ 的假设函数后，该如何构造损失函数求解最优参数 $`\theta`$？延续第 02 章“概率分布假设 + 极大似然估计（MLE）”的思想：面对只取 $`0`$ 或 $`1`$ 的离散标签，统治抛硬币试验的**伯努利分布**（Bernoulli Distribution）自然登场。

给定特征 $`x`$ 与参数 $`\theta`$，假设标签服从成功概率为 $`h_\theta(x)`$ 的伯努利分布：$`P(y = 1 \mid x; \theta) = h_\theta(x)`$，$`P(y = 0 \mid x; \theta) = 1 - h_\theta(x)`$。利用指数开关技巧将两式合写为一个紧凑表达式：

$$
p(y \mid x; \theta) = \left(h_\theta(x)\right)^y \left(1 - h_\theta(x)\right)^{1 - y}
$$

对独立同分布的 $`n`$ 条样本写出联合似然 $`L(\theta) = \prod_{i=1}^n p(y^{(i)} \mid x^{(i)}; \theta)`$ 并取自然对数得对数似然 $`\ell(\theta)`$；再取负号除以 $`n`$ 转化为最小化目标，便导出了著名的**平均二元交叉熵损失（Binary Cross-Entropy, BCE）**：

$$
\ell(\theta) = \sum_{i=1}^{n}\left[y^{(i)}\ln h_\theta(x^{(i)}) + (1 - y^{(i)})\ln\left(1 - h_\theta(x^{(i)})\right)\right], \qquad J(\theta) = -\frac{1}{n}\ell(\theta)
$$

> [!IMPORTANT]
> **【原书 Remark 2.1.1 深化：Logit 等价表达与工业级防溢出恒等式】**  
> 记单样本线性打分为 $`t = \theta^\top x`$，将 $`h_\theta(x) = \frac{1}{1+e^{-t}}`$ 与 $`1 - h_\theta(x) = \frac{e^{-t}}{1+e^{-t}} = \frac{1}{1+e^t}`$ 代入单样本负对数似然：
>
> $$
> \ell_{\mathrm{logistic}}(t, y) = -\left[y\ln\frac{1}{1 + e^{-t}} + (1 - y)\ln\frac{1}{1 + e^t}\right] = y\ln\left(1 + e^{-t}\right) + (1 - y)\ln\left(1 + e^t\right)
> $$
>
> **工程溢出风险与完美化解**：若在代码中直接按上式计算，当打分 $`t = 1000`$ 时，`np.exp(1000)` 会瞬间超出双精度上限溢出为 `inf`，与 `1 - y = 0` 相乘直接报 `NaN`。利用对数提取公因式 $`\ln(1 + e^u) = u + \ln(1 + e^{-u})`$ 分段化简：
> - 当 $`t \ge 0`$ 时：$`\ell_{\mathrm{logistic}}(t,y) = y\ln(1+e^{-t}) + (1-y)\left(t + \ln(1+e^{-t})\right) = t - ty + \ln(1+e^{-t})`$；
> - 当 $`t < 0`$ 时：$`\ell_{\mathrm{logistic}}(t,y) = y\left(-t + \ln(1+e^t)\right) + (1-y)\ln(1+e^t) = 0 - ty + \ln(1+e^t)`$。
>
> 两种情形严丝合缝地合并为深度学习框架（如 PyTorch `BCEWithLogitsLoss`）底层标配的**绝对防溢出恒等式**：
>
> $$
> \ell_{\mathrm{logistic}}(t, y) = \max(t, 0) - t y + \ln\left(1 + e^{-\lvert t \rvert}\right)
> $$
>
> 因为指数 $`-\lvert t \rvert \le 0`$ 永远成立，$`e^{-\lvert t \rvert}`$ 被牢牢限制在 $`(0, 1]`$ 区间内，面对任何极端正负输入都绝无上溢风险。

---

## 二、 梯度求导的“分母奇迹相消”

> [!IMPORTANT]
> **【零跳步推导：逻辑回归梯度公式为何与线性回归完全同构】**  
> 对单样本负对数似然 $`-\ell(\theta) = -\left[y\ln g(z) + (1 - y)\ln\left(1 - g(z)\right)\right]`$（其中 $`z = \theta^\top x`$）关于第 $`j`$ 个参数 $`\theta_j`$ 应用链式法则与 03.1 节证得的 $`g'(z) = g(z)(1-g(z))`$：
>
> $$
> \begin{aligned}
> \frac{\partial (-\ell)}{\partial \theta_j} &= -\left(\frac{y}{g(z)} - \frac{1 - y}{1 - g(z)}\right) \cdot \frac{\partial g(z)}{\partial z} \cdot \frac{\partial z}{\partial \theta_j} \\
> &= -\frac{y\left(1 - g(z)\right) - (1 - y)g(z)}{g(z)\left(1 - g(z)\right)} \cdot \left[g(z)\left(1 - g(z)\right)\right] \cdot x_j \\
> &= -\left(y - g(z)\right) x_j = \left(h_\theta(x) - y\right) x_j
> \end{aligned}
> $$
>
> 对全部 $`n`$ 条样本求平均并打包为矩阵乘法，立得逻辑回归的全样本批量梯度：
>
> $$
> \nabla_\theta J(\theta) = \frac{1}{n}\sum_{i=1}^{n}\left(h_\theta(x^{(i)}) - y^{(i)}\right)x^{(i)} = \frac{1}{n} X^\top (h - \vec{y}) \in \mathbb{R}^{(d+1) \times 1}
> $$
>
> 请特别留意第二步的关键约分：对数求导分母中的 $`g(z)(1-g(z))`$ 与 Sigmoid 导数分子中的 $`g(z)(1-g(z))`$ **完全抵消**。这不仅让梯度结构与线性回归 $`\frac{1}{n}X^\top(X\theta - \vec{y})`$ 惊人一致（第 04 章广义线性模型 GLM 将揭示背后的指数族统一律），更直接消除了饱和区梯度消失隐患。

---

## 三、 大厂算法岗面试必考深水区两连问

> [!WARNING]
> **【面试必考追问 1：为什么逻辑回归必须搭配交叉熵（BCE），而不能搭配均方误差（MSE）？】**  
> 完整回答须涵盖**全局地形凸性**与**饱和区梯度动力学**两层机理：
> 1. **损失地形由凸变非凸**：交叉熵 $`J_{\mathrm{BCE}}(\theta)`$ 是全空间严格光滑的全局凸函数（03.4 节给出海森矩阵证明），绝无局部最优陷阱；而将非线性 Sigmoid 嵌入平方损失 $`\frac{1}{2}(g(\theta^\top x) - y)^2`$ 后，二阶导数在许多区间变为负值，损失曲面沦为遍布局部极小值与平坦高原的非凸地形。
> 2. **预测极度自信却完全预测错误时，MSE 陷入“饱和梯度消失死锁”**：对比两者关于线性打分 $`z`$ 的梯度（见 03.1 节**图 3.2 右栏**）：
>
> $$
> \frac{\partial \ell_{\mathrm{BCE}}}{\partial z} = p - y, \qquad \frac{\partial \ell_{\mathrm{MSE}}}{\partial z} = (p - y) \cdot g'(z) = (p - y)\,p(1 - p)
> $$
>
> 当真实标签 $`y = 1`$，而当前参数极其糟糕给出 $`z = -5`$（预测概率 $`p \approx 0.0067`$，即**错得彻底且极度自信**）时，BCE 梯度模长高达 $`\lvert p - 1 \rvert = 0.9933`$，全力推动参数纠错；而 MSE 因为没有对数分母抵消 $`g'(z)`$，白白多乘了一个逼近零的饱和导数 $`p(1-p) \approx 0.00665`$，导致梯度坍缩至 $`0.0066`$（衰减 **150 倍**；若 $`z = -10`$ 更衰减逾 **22000 倍**），陷入“错得越重、改得越慢”的死锁状态。

> [!WARNING]
> **【面试必考追问 2：当训练数据完全线性可分时，不加任何正则项的标准逻辑回归训练下去会发生什么灾难？】**  
> 若存在超平面法向量 $`\theta_0`$ 能将正负样本零误差切开（所有正例 $`\theta_0^\top x^{(i)} > 0`$，所有负例 $`\theta_0^\top x^{(i)} < 0`$），保持超平面方向不变并将参数无限同向拉长 $`\theta = c\theta_0`$（$`c \to +\infty`$），所有正例预测概率将无限逼近 $`1`$、负例无限逼近 $`0`$，使交叉熵损失 $`J(c\theta_0)`$ 单调递减趋近于下确界 $`0`$，但**在有限实数空间内永远达不到梯度为零的驻点**。  
> 后果是梯度下降会将权重范数 $`\lVert \theta \rVert_2`$ 永无止境地推向 $`+\infty`$（**权重爆炸**），使 Sigmoid 退化为垂直陡崖，对测试集边缘微噪样本输出极端武断的过拟合概率并引发数值溢出。工程上只需加上轻微的 **$`L_2`$ 正则项** $`\frac{\lambda}{2}\lVert \theta_{1:d} \rVert_2^2`$（对应贝叶斯高斯先验 MAP 估计），平方增长的惩罚力便会将参数稳稳锁定在唯一的有限全局最优解处。

---

<div align="center">

[← 上一节：03.1 Sigmoid 与对数几率](01_线性回归分类崩坏、Sigmoid与对数几率直觉.md) · [本章目录](README.md) · [下一节：03.3 硬阈值感知机几何对照 →](03_硬阈值感知机几何机制与收敛边界对照.md)

</div>
