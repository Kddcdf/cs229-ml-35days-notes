<div align="center">

[← 上一节：Day 03 逻辑回归、感知机与二阶牛顿法](01_Day03_逻辑回归、感知机与二阶牛顿法.md) · [本章目录（第 02 章）](README.md) · [返回仓库首页](../README.md)

# Day 04 · 多分类 Softmax、广义线性模型（GLM）与工业评估指标

**所属章节**：第 02 章 分类模型、广义线性模型与生成式学习 · **教材锚点**：`main_notes.pdf` Ch 2 §2.3 & Ch 3 (p.25–34) + 工业界评估指标增补  
**配套源码**：[`code/day04_softmax_glm_and_auc.py`](../code/day04_softmax_glm_and_auc.py)

</div>

---

<p align="center">
  <img src="../assets/figures/ch04_causal_roadmap.png" width="94%" alt="Day 04 本节四模块因果演进脉络图" />
</p>

---

## 一、 开场衔接复盘与多分类建模痛点：从二元对立走向多类互斥竞争（§2.3 前半）

> [!TIP]
> **【开场三分钟复盘：连接 Day 02–03 与今日主线的三条桥梁】**
> 1. **从二元 Sigmoid 到多类归一化**：上一节我们用 $`g(z) = \frac{1}{1 + e^{-z}}`$ 把一维线性打分 $`z = \theta^\top x`$ 映射为二元正类概率，其底层是对数几率线性方程 $`\ln\frac{p}{1-p} = \theta^\top x`$。今天当类别数从 $`2`$ 扩展到 $`k`$ 类（甚至大语言模型的 $`15`$ 万词表 Token）时，我们将看到二分类 Sigmoid 其实只是多分类 **Softmax** 在 $`k = 2`$ 时的特例（注：Day 03 的随堂习题批改归档栏长期开放，你随时完成后发给我即可补入）。
> 2. **防溢出工程思维一脉相承**：Day 03 为了避开 `exp(1000)` 上溢对 Sigmoid 做了正负分段掩码；今天在多分类 Softmax 与交叉熵中，我们将利用其数学上的“**平移不变性**”导出工业框架标配的 **`Max-Shift`** 与 **`Log-Sum-Exp`** 恒等变形。
> 3. **原书第 24 页留下的核心悬念**：为什么最小二乘线性回归与逻辑回归明明源自完全不同的概率假设与非线性变换，求导出来的梯度更新式却都长成 $`(h_\theta(x) - y)x`$ 的同一副模样？本节第三部分将通过**广义线性模型**（GLM）与指数族分布给出彻底解答。

在真实业务中，离散预测目标往往不止两个互斥状态，即 $`y \in \{1, 2, \dots, k\}`$：例如将邮件分为“垃圾广告、个人通信、工作事务”三类（$`k = 3`$），将手写数字分为 $`0 \sim 9`$ 十类（$`k = 10`$），或者让大语言模型在词表 $`V`$ 中预测下一个词（$`k = \lvert V \rvert \approx 1.5 \times 10^5`$）。

### 1.1 为什么不能直接回归整数编号，或硬凑 $`k`$ 个独立二分类器

面对 $`y \in \{1, 2, \dots, k\}`$，初学者最容易想到的两种朴素方案都会在数学上碰壁：
1. **不能直接用单输出线性回归拟合编号 $`1, 2, \dots, k`$**：类别编号只是人为赋予的符号标签，彼此没有大小与等距关系。若强行令“垃圾邮件=1、个人邮件=2、工作邮件=3”，就等于向模型灌输了“个人邮件刚好处于垃圾邮件与工作邮件正中间”的荒谬几何假象，换一种编号顺序就会训出截然不同的模型。
2. **不能简单拼接 $`k`$ 个互不通气的独立 Sigmoid 二分类器**：如果为每个类别单独训一个二元逻辑回归输出 $`p_j = \sigma(\theta_j^\top x)`$，由于彼此缺少全局耦合约束，$`k`$ 个预测概率之和 $`\sum_{j=1}^k p_j`$ 既可能等于 $`0.12`$ 也可能等于 $`2.70`$，无法构成合法的概率分布，在需要严格概率语义的下游任务（如自回归语言模型采样、多动作强化学习策略或期望收益估算）中直接失效。

### 1.2 Softmax 映射、平移不变性与二分类退化等价性

既然单次试验在 $`k`$ 个互斥结果中必居其一，条件分布 $`p(y \mid x; \Theta)`$ 自然应当服从参数为 $`(\phi_1, \dots, \phi_k)`$ 的**类别分布**（Categorical Distribution，即试验次数为 $`1`$ 的多项分布 Multinomial Distribution），满足两大硬性公理：每个分量非负 $`\phi_i \ge 0`$，且总和恒等于 $`1`$（$`\sum_{i=1}^k \phi_i = 1`$）。

为此，我们为每一个类别 $`i \in \{1, \dots, k\}`$ 配备专属的权重向量 $`\theta_i \in \mathbb{R}^{d+1}`$（含截距项），先算出样本在各个类别上的原始线性打分向量 $`t = (t_1, \dots, t_k)^\top = (\theta_1^\top x, \dots, \theta_k^\top x)^\top \in \mathbb{R}^k`$（工程界统称为 **Logits**）。为了把可正可负的实数打分同时变成非负数并强制总和归一，最自然的两步变换是“**先逐项取指数变正数，再除以总和做归一化**”，由此定义 **Softmax 函数** $`\mathrm{softmax}: \mathbb{R}^k \to \mathbb{R}^k`$：

$$
P(y = i \mid x; \Theta) = \phi_i = \frac{\exp(t_i)}{\sum_{j=1}^{k} \exp(t_j)} = \frac{\exp(\theta_i^\top x)}{\sum_{j=1}^{k} \exp(\theta_j^\top x)}, \qquad i = 1, \dots, k
$$

把 $`k`$ 个参数列向量横向拼成参数矩阵 $`\Theta = [\theta_1, \theta_2, \dots, \theta_k] \in \mathbb{R}^{(d+1) \times k}`$，对含 $`n`$ 条样本的设计矩阵 $`X \in \mathbb{R}^{n \times (d+1)}`$，一次矩阵乘法 $`T = X\Theta \in \mathbb{R}^{n \times k}`$ 就能并行算出所有样本在全部类别上的 Logits。深入理解 Softmax 需要吃透它的三条核心性质：

<p align="center">
  <img src="../assets/figures/ch04_softmax_boundaries_and_temperature.png" width="94%" alt="三分类Softmax分片线性超平面决策域与温度系数概率锐化平滑对比图" />
  <br/>
  <sub><b>图 4.1</b>：三分类 Softmax 回归在二维特征平面切出的分片线性凸决策域（左）；温度缩放对输出分布熵与尖锐度的调控机制（右）</sub>
</p>

1. **分片线性超平面决策边界与温度缩放**（对照**图 4.1**）：模型判别类别 $`i`$ 胜过类别 $`j`$（即 $`\phi_i \ge \phi_j`$），因指数函数严格单调递增，等价于 $`(\theta_i - \theta_j)^\top x \ge 0`$。因此任意两类之间的分界线依然是**线性超平面**，$`k`$ 个类别共同把特征空间划分为若干凸多面体区域（图 4.1 左栏）。而在大模型解码时，常对打分除以温度超参数 $`\tau > 0`$ 计算 $`\mathrm{softmax}(t / \tau)`$：当 $`\tau \to 0^+`$ 时最大打分差距被急剧拉大，分布坍缩为独热 **One-hot**（贪心解码 `argmax`，这也是“Soft-max”得名“软化最大值”的由来）；当 $`\tau \to +\infty`$ 时各项打分趋于相等，输出退化为 $`1/k`$ 均匀分布（图 4.1 右栏）。
2. **平移不变性**（Shift Invariance）与 **`Max-Shift` 绝对防溢出**：对任意实常数 $`c \in \mathbb{R}`$，将每个类别打分同时减去 $`c`$，输出概率分毫不变：

$$
\frac{\exp(t_i - c)}{\sum_{j=1}^{k} \exp(t_j - c)} = \frac{e^{-c}\exp(t_i)}{e^{-c}\sum_{j=1}^{k} \exp(t_j)} = \frac{\exp(t_i)}{\sum_{j=1}^{k} \exp(t_j)}
$$

   在计算机 `float64` 中，$`\exp(710)`$ 即上溢为 `inf`，$`\exp(-750)`$ 全下溢为 `0.0` 导致 `0 / 0 = nan`。工程手撕 Softmax 时，**必须令平移常数取当前样本的最大打分 $`c = m = \max_{1 \le j \le k} t_j`$**。平移后每一项指数 $`t_j - m \le 0`$，故 $`\exp(t_j - m) \in (0, 1]`$ **永不上溢**；且最大值所在位置恰有 $`\exp(0) = 1`$，保证分母 $`\ge 1`$ **永不下溢除零**。
3. **参数冗余与 $`k = 2`$ 退化为二分类逻辑回归**：同理，若将全部 $`k`$ 个权重向量同时减去任意向量 $`\psi \in \mathbb{R}^{d+1}`$（即 $`\theta_i' = \theta_i - \psi`$），内积同步平移 $`c = \psi^\top x`$，预测概率完全不变。这意味着 $`k`$ 组参数其实只有 $`k - 1`$ 组自由度（称为**过参数化** Over-parameterization）。当 $`k = 2`$ 时，取 $`\psi = \theta_2`$ 将第 2 类固定为零基准（$`\theta_2' = \mathbf{0}`$），并记 $`\theta = \theta_1 - \theta_2`$，则第 1 类预测概率化为：

$$
P(y = 1 \mid x) = \frac{e^{\theta_1^\top x}}{e^{\theta_1^\top x} + e^{\theta_2^\top x}} = \frac{e^{(\theta_1 - \theta_2)^\top x}}{e^{(\theta_1 - \theta_2)^\top x} + 1} = \frac{1}{1 + e^{-\theta^\top x}}
$$

   这与 Day 03 的二分类 Sigmoid 公式逐字吻合。在现代深度学习与 `PyTorch` 中，为保持矩阵对称性与代码简洁，我们统一保留全部 $`k`$ 列参数 $`\Theta \in \mathbb{R}^{(d+1)\times k}`$；一旦加入 $`L_2`$ 正则项 $`\frac{\lambda}{2}\sum_{j=1}^k \lVert \theta_j \rVert_2^2`$，二次惩罚会自动打破平移无穷多解，将最优权重唯一锁定在满足 $`\sum_{j=1}^k \theta_j = \mathbf{0}`$ 的最小范数中心化解上。

---

## 二、 多分类交叉熵损失与零跳步梯度求导（§2.3 后半）

对单条样本 $`(x, y)`$（其中真实标签 $`y \in \{1, \dots, k\}`$），极大似然估计等价于最小化真实类别对应预测概率的**负对数似然**，即原书公式 (2.14) 定义的**多分类交叉熵损失**（Cross-Entropy Loss）：

$$
\ell_{\mathrm{ce}}(t, y) = -\ln P(y \mid x; \Theta) = -\ln \frac{\exp(t_y)}{\sum_{j=1}^{k} \exp(t_j)} = -t_y + \ln \sum_{j=1}^{k} \exp(t_j)
$$

注意上式最右端拆开对数后的等价形式：令 $`m = \max_j t_j`$，即可写成**绝对防上下溢的 `Log-Sum-Exp` 损失公式**：

$$
\ell_{\mathrm{ce}}(t, y) = -t_y + m + \ln \sum_{j=1}^{k} \exp(t_j - m)
$$

这也正是 `PyTorch` 中 `nn.CrossEntropyLoss(logits, y)` 要求直接传入**未归一化的原始 `logits`**（严禁先手动套一层 `Softmax` 再传进去）的根本工程原因：若先算 `phi = softmax(t)`，极小类的概率会先一步浮点下溢成 `0.0`，随后 `log(0.0)` 产生 `-inf`，而直接用 `Log-Sum-Exp` 在对数域一步算出 $`\ln \phi_y`$ 则在任意极端打分下都保持机器最高精度。

> [!IMPORTANT]
> **【补齐原书第 27 页跳步：多分类交叉熵对 Logits 与参数矩阵的零跳步求导】**  
> 原书第 27 页仅写了一句 *"By basic calculus, we can derive $`\partial \ell_{\mathrm{ce}} / \partial t_i = \phi_i - \mathbb{I}\{y = i\}`$"* 便跳过了推导。我们从拆开后的极简式 $`\ell_{\mathrm{ce}}(t, y) = -t_y + \ln \sum_{j=1}^k e^{t_j}`$ 出发，对第 $`i`$ 个打分分量 $`t_i`$ 求偏导：
> 1. **第一项 $`-t_y`$ 对 $`t_i`$ 求偏导**：当求导下标恰好命中真实类别（$`i = y`$）时导数为 $`-1`$；当求导下标为其他非真实类别（$`i \neq y`$）时，$`t_y`$ 不含 $`t_i`$，导数为 $`0`$。引入指示函数 $`\mathbb{I}\{y = i\}`$（真为 $`1`$，假为 $`0`$），两种情形统一写作 $`-\mathbb{I}\{y = i\}`$。
> 2. **第二项对数配分项 $`\ln \sum_{j=1}^k e^{t_j}`$ 对 $`t_i`$ 求偏导**：外层对数求导得倒数，内层求和仅第 $`j = i`$ 项含 $`t_i`$，导数为 $`e^{t_i}`$：
>
> $$
> \frac{\partial}{\partial t_i} \ln \sum_{j=1}^{k} e^{t_j} = \frac{1}{\sum_{j=1}^{k} e^{t_j}} \cdot \frac{\partial}{\partial t_i}\left(\sum_{j=1}^{k} e^{t_j}\right) = \frac{e^{t_i}}{\sum_{j=1}^{k} e^{t_j}} = \phi_i
> $$
>
> 3. **合并并推广至全批量矩阵梯度**：将两项相加即得单样本对打分向量 $`t \in \mathbb{R}^k`$ 的梯度：
>
> $$
> \frac{\partial \ell_{\mathrm{ce}}(t, y)}{\partial t_i} = \phi_i - \mathbb{I}\{y = i\} \implies \nabla_t \ell_{\mathrm{ce}}(t, y) = \phi - e_y \in \mathbb{R}^{k \times 1}
> $$
>
>    其中 $`e_y \in \{0, 1\}^k`$ 是仅第 $`y`$ 位为 $`1`$、其余全为 $`0`$ 的独热（One-hot）标准基向量。再由链式法则，因 $`t_i = \theta_i^\top x`$ 对 $`\theta_i`$ 的导数为 $`x`$，故 $`\nabla_{\theta_i} \ell_{\mathrm{ce}} = (\phi_i - \mathbb{I}\{y = i\}) x`$。对全部 $`n`$ 条样本取平均，记预测概率矩阵为 $`P \in \mathbb{R}^{n \times k}`$、独热真实标签矩阵为 $`Y \in \{0, 1\}^{n \times k}`$，核对维度 $`(d+1, n) \times (n, k) \to (d+1, k)`$，一步得到全批量参数矩阵梯度：
>
> $$
> \nabla_{\Theta} J(\Theta) = \frac{1}{n} X^\top (P - Y) \in \mathbb{R}^{(d+1) \times k}
> $$
>
> 这个公式有着极强的物理直觉：**对于真实类别那一列，梯度系数 $`\phi_y - 1 < 0`$，负梯度更新把该类权重拉向样本特征 $`x`$ 以抬高其得分；对于所有非真实类别列，梯度系数 $`\phi_i - 0 = \phi_i > 0`$，哪个错误类别抢走的预测概率 $`\phi_i`$ 越大，负梯度就以越大的力度把它的权重推离 $`x`$**。

---

## 三、 广义线性模型（GLM）：用指数族分布大一统回归与分类（Ch 3 §3.1–3.2）

走到这里，请对比这三天推出的三个梯度公式：
- **线性回归**（高斯噪声）：$`\nabla_\theta J = \frac{1}{n}X^\top (h_\theta(X) - \vec{y})`$, 其中 $`h_\theta(x) = \theta^\top x`$；
- **逻辑回归**（伯努利分布）：$`\nabla_\theta J = \frac{1}{n}X^\top (h_\theta(X) - \vec{y})`$, 其中 $`h_\theta(x) = \frac{1}{1 + e^{-\theta^\top x}}`$；
- **Softmax 回归**（类别分布）：$`\nabla_\Theta J = \frac{1}{n}X^\top (P - Y)`$, 每一列依然是“预测期望减去真实观测再乘输入特征”。

这绝非巧合，而是因为高斯分布、伯努利分布、类别分布以及建模计数的泊松分布全部隶属于同一个更高维度的概率母体——**指数族分布**（The Exponential Family），由它生长出的整套监督学习体系就是**广义线性模型**（Generalized Linear Models, GLMs）。

<p align="center">
  <img src="../assets/figures/ch04_glm_unification_framework.png" width="95%" alt="广义线性模型GLM指数族概率大一统架构图" />
  <br/>
  <sub><b>图 4.2</b>：广义线性模型（GLM）大一统全景：从同一指数族母式与配分函数矩恒等式自动生长出四大经典回归与分类模型</sub>
</p>

### 3.1 指数族分布母式与对数配分函数的两大黄金矩恒等式（§3.1）

若一族概率分布（连续型为密度，离散型为质量函数）在固定函数 $`b, T, a`$ 下可以改写为如下标准形式，则称其属于**指数族分布**：

$$
p(y; \eta) = b(y) \exp\left(\eta^\top T(y) - a(\eta)\right)
$$

其中四个构件各司其职：
- **$`\eta`$：自然参数**（Natural / Canonical Parameter），是决定分布具体形态的核心控制旋钮；
- **$`T(y)`$：充分统计量**（Sufficient Statistic），提取观测值 $`y`$ 中与参数有关的全部信息（绝大多数单输出分布中直接有 $`T(y) = y`$）；
- **$`b(y)`$：基底度量**（Base Measure），仅与 $`y`$ 有关、不含参数 $`\eta`$ 的缩放因子；
- **$`a(\eta)`$：对数配分函数**（Log-Partition Function / Cumulant Function）。它的职责是充当**归一化调节阀**：因为全空间概率积分（或离散求和）必须等于 $`1`$，即 $`\int b(y)\exp(\eta^\top T(y) - a(\eta))\,dy = 1`$，把不含 $`y`$ 的 $`e^{-a(\eta)}`$ 提出来移项取对数，立得 $`a(\eta) = \ln \int b(y)\exp(\eta^\top T(y))\,dy`$。

> [!IMPORTANT]
> **【填平原书第 3 章隐藏枢纽：零跳步证明对数配分函数 $`a(\eta)`$ 的一阶期望与二阶方差定理】**  
> 原书第 3 章正文没有展开 $`a(\eta)`$ 的导数性质，导致读者看不清 GLM 为何必然凸且梯度必然同形。我们在积分与求导可交换的常规正则条件下（离散求和完全同理），对恒等式 $`\int b(y)\exp(\eta^\top T(y) - a(\eta))\,dy = 1`$ 两边关于自然参数 $`\eta`$ 求导（先看标量 $`\eta`$ 情形，向量情形逐分量完全一致）：
> 1. **一阶导数等于充分统计量的期望 $`a'(\eta) = \mathbb{E}[T(y); \eta]`$**：
>
> $$
> \begin{aligned}
> \frac{d}{d\eta}\int b(y)\exp\left(\eta T(y) - a(\eta)\right)dy &= 0 \\
> \implies \int \underbrace{b(y)\exp\left(\eta T(y) - a(\eta)\right)}_{p(y;\eta)} \cdot \left(T(y) - a'(\eta)\right) dy &= 0 \\
> \implies \int T(y)p(y;\eta)\,dy - a'(\eta)\underbrace{\int p(y;\eta)\,dy}_{=1} &= 0 \implies a'(\eta) = \mathbb{E}[T(y); \eta]
> \end{aligned}
> $$
>
> 2. **二阶导数等于充分统计量的方差 $`a''(\eta) = \mathrm{Var}[T(y); \eta] \ge 0`$**：对上一行中间的等式 $`\int p(y;\eta)(T(y) - a'(\eta))\,dy = 0`$ 再关于 $`\eta`$ 求一次导（应用乘积求导法则，注意 $`\frac{\partial p(y;\eta)}{\partial \eta} = p(y;\eta)(T(y) - a'(\eta))`$）：
>
> $$
> \begin{aligned}
> \int p(y;\eta)\left(T(y) - a'(\eta)\right)^2 dy + \int p(y;\eta)\left(-a''(\eta)\right) dy &= 0 \\
> \implies a''(\eta) = \int \left(T(y) - \mathbb{E}[T(y)]\right)^2 p(y;\eta)\,dy &= \mathrm{Var}[T(y); \eta] \ge 0
> \end{aligned}
> $$
>
> **一剑封喉的统一优化定理**：现在只需令自然参数与输入特征线性绑定 **$`\eta = \theta^\top x`$**，并取模型预测为条件期望 **$`h_\theta(x) = \mathbb{E}[T(y) \mid x; \theta] = a'(\theta^\top x)`$**。写出单样本负对数似然 $`-\ln p(y \mid x; \theta) = -\ln b(y) - (\theta^\top x)T(y) + a(\theta^\top x)`$，对 $`\theta`$ 求一阶梯度与二阶海森矩阵：
>
> $$
> \nabla_\theta (-\ln p) = \left(-T(y) + a'(\theta^\top x)\right)x = \left(h_\theta(x) - T(y)\right)x, \qquad \nabla_\theta^2 (-\ln p) = a''(\theta^\top x)\,x x^\top = \mathrm{Var}[T(y)\mid x]\,x x^\top \succeq 0
> $$
>
> 真相水落石出：**只要一个模型属于标准广义线性模型（GLM），无论它底层是高斯、伯努利、类别分布还是泊松分布，它的极大似然梯度永远自动长成“（预测值 $`-`$ 真实值）$`\times`$ 特征 $`x`$”，且因为任何随机变量的方差恒非负，它的负对数似然损失曲面永远在全空间天然是全局凸函数**。

### 3.2 GLM 三大建模公设与四大经典模型同源推导配方（§3.2）

有了指数族母体，原书第 3.2 节给出了面对任意新预测任务构造广义线性模型的**标准三步配方**：
1. **分布假设**：根据目标变量 $`y`$ 的物理类型（实数、0/1、多分类、非负整数计数等），假设给定 $`x`$ 后 $`y \mid x; \theta \sim \mathrm{ExponentialFamily}(\eta)`$；
2. **预测目标**：设定模型输出假设函数为充分统计量的条件期望 $`h_\theta(x) = \mathbb{E}[T(y) \mid x; \theta]`$（由上节定理，它永远自动等于 $`g(\eta) = \nabla_\eta a(\eta)`$，函数 $`g`$ 称为**正则响应函数** Canonical Response Function，其反函数 $`g^{-1}`$ 称为**正则连接函数** Canonical Link Function）；
3. **线性设计**：假设自然参数与输入特征呈线性关系 $`\eta = \theta^\top x`$（若 $`\eta`$ 为向量则每个分量 $`\eta_i = \theta_i^\top x`$）。

下面我们用这套流水线配方，零跳步一次性推导出四大核心模型（包括原书留作思考的类别分布与门店客流泊松回归）：

1. **高斯分布**（固定方差 $`\sigma^2 = 1`$）→ **普通最小二乘线性回归**：
   将密度展开配凑：$`p(y; \mu) = \frac{1}{\sqrt{2\pi}}\exp\left(-\frac{1}{2}(y - \mu)^2\right) = \left[\frac{1}{\sqrt{2\pi}}e^{-y^2/2}\right] \exp\left(\mu y - \frac{1}{2}\mu^2\right)`$。逐项比对母式即得 $`b(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}`$，$`T(y) = y`$，**自然参数 $`\eta = \mu`$**，**对数配分函数 $`a(\eta) = \frac{1}{2}\mu^2 = \frac{1}{2}\eta^2`$**。求导并代入 $`\eta = \theta^\top x`$ 得正则响应函数为恒等映射：$`h_\theta(x) = a'(\eta) = \eta = \theta^\top x`$。

2. **伯努利分布** $`\mathrm{Bernoulli}(\phi)`$ → **二分类逻辑回归**（Sigmoid 自然涌现）：
   对 $`y \in \{0, 1\}`$，将质量函数取指数对数恒等变形：

$$
p(y; \phi) = \phi^y (1 - \phi)^{1 - y} = \exp\left(y\ln\phi + (1 - y)\ln(1 - \phi)\right) = 1 \cdot \exp\left(\underbrace{\ln\left(\frac{\phi}{1 - \phi}\right)}_{\eta} \cdot \underbrace{y}_{T(y)} - \underbrace{\left(-\ln(1 - \phi)\right)}_{a(\eta)}\right)
$$

   读出自然参数恰为对数几率 $`\eta = \ln\frac{\phi}{1-\phi}`$。从中反解 $`\phi`$：由 $`e^\eta = \frac{\phi}{1-\phi}`$ 得 $`e^\eta - \phi e^\eta = \phi \implies \phi = \frac{e^\eta}{1 + e^\eta} = \frac{1}{1 + e^{-\eta}}`$，代入 $`a(\eta) = -\ln(1 - \phi) = -\ln\frac{1}{1+e^\eta} = \ln(1 + e^\eta)`$。于是**无需任何人为猜测，Sigmoid 函数作为伯努利族的正则响应函数自动涌现**：$`h_\theta(x) = a'(\eta) = \frac{1}{1 + e^{-\theta^\top x}}`$。

3. **类别分布** $`\mathrm{Categorical}(\phi_1, \dots, \phi_k)`$ → **多分类 Softmax 回归**：
   因约束 $`\phi_k = 1 - \sum_{i=1}^{k-1}\phi_i`$，只有前 $`k - 1`$ 个概率自由独立。定义 $`(k - 1)`$ 维充分统计量向量 $`T(y) \in \{0, 1\}^{k-1}`$，其第 $`i`$ 分量为 $`T(y)_i = \mathbb{I}\{y = i\}`$（若 $`y = k`$ 则 $`T(y) = \mathbf{0}`$）。将单样本概率写成指数族标准型：

$$
p(y; \phi) = \left(\prod_{i=1}^{k-1} \phi_i^{\mathbb{I}\{y=i\}}\right) \phi_k^{1 - \sum_{i=1}^{k-1}\mathbb{I}\{y=i\}} = \exp\left(\sum_{i=1}^{k-1} \underbrace{\ln\left(\frac{\phi_i}{\phi_k}\right)}_{\eta_i} T(y)_i + \ln\phi_k\right)
$$

   由 $`\eta_i = \ln(\phi_i / \phi_k)`$ 得 $`\phi_i = \phi_k e^{\eta_i}`$；对所有 $`k`$ 类求和归一（记基准类 $`\eta_k = 0`$）：$`\sum_{j=1}^k \phi_j = \phi_k \sum_{j=1}^k e^{\eta_j} = 1 \implies \phi_k = \frac{1}{\sum_{j=1}^k e^{\eta_j}}`$，回代即导出 $`\phi_i = \frac{e^{\eta_i}}{\sum_{j=1}^k e^{\eta_j}}`$ 与 $`a(\eta) = -\ln\phi_k = \ln\sum_{j=1}^k e^{\eta_j}`$。令 $`\eta_i = \theta_i^\top x`$，便严丝合缝生长出 **Softmax 回归**。

4. **泊松分布** $`\mathrm{Poisson}(\lambda)`$ → **非负整数计数的泊松回归**（原书 §3.2 门店客流 / 网页点击数建模）：
   当预测目标是“未来一小时进店顾客数”或“单次推荐列表用户点击商品件数” $`y \in \{0, 1, 2, \dots\}`$ 时，$`y`$ 服从泊松分布 $`p(y; \lambda) = \frac{\lambda^y e^{-\lambda}}{y!}`$（$`\lambda > 0`$）。将含参数项收入 `exp`：

$$
p(y; \lambda) = \underbrace{\frac{1}{y!}}_{b(y)} \exp\left(\underbrace{(\ln\lambda)}_{\eta} \cdot \underbrace{y}_{T(y)} - \underbrace{\lambda}_{a(\eta)}\right) = \frac{1}{y!} \exp\left(\eta y - e^\eta\right)
$$

   可见 $`\eta = \ln\lambda \implies \lambda = e^\eta`$，对数配分函数为 $`a(\eta) = e^\eta`$。验证矩恒等式：期望 $`\mathbb{E}[y] = a'(\eta) = e^\eta = \lambda`$，方差 $`\mathrm{Var}[y] = a''(\eta) = e^\eta = \lambda`$（瞬间顺带证出了概率论中泊松分布均值与方差均等于 $`\lambda`$ 的经典结论）。接入 $`\eta = \theta^\top x`$，即得**泊松回归**假设函数 **$`h_\theta(x) = e^{\theta^\top x} > 0`$**，天然保证预测计数严格为正，且负对数似然梯度依然是 $`\frac{1}{n}X^\top (e^{X\theta} - \vec{y})`$。

| 业务目标类型 | 条件分布假设 | 自然参数 $`\eta`$ | 对数配分函数 $`a(\eta)`$ | 正则响应函数 $`h_\theta(x) = \nabla_\eta a(\eta)`$ | 导出的经典模型与损失 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **连续实数预测** | 高斯 $`\mathcal{N}(\mu, 1)`$ | $`\mu`$ | $`\frac{1}{2}\eta^2`$ | $`\theta^\top x`$ | 线性回归（均方误差 MSE） |
| **二元分类概率** | 伯努利 $`\mathrm{Bernoulli}(\phi)`$ | $`\ln\frac{\phi}{1-\phi}`$ | $`\ln(1 + e^\eta)`$ | $`\frac{1}{1 + e^{-\theta^\top x}}`$ | 逻辑回归（二元交叉熵 BCE） |
| **多类互斥概率** | 类别 $`\mathrm{Categorical}(\phi)`$ | $`\ln\frac{\phi_i}{\phi_k}`$ | $`\ln\sum_{j=1}^k e^{\eta_j}`$ | $`\frac{e^{\theta_i^\top x}}{\sum_{j=1}^k e^{\theta_j^\top x}}`$ | Softmax 回归（多类交叉熵） |
| **非负整数计数** | 泊松 $`\mathrm{Poisson}(\lambda)`$ | $`\ln\lambda`$ | $`e^\eta`$ | $`e^{\theta^\top x}`$ | 泊松回归（计数负对数似然） |

---

## 四、 【必补工业界盲区 1】分类与排序评估指标体系：从混淆矩阵、ROC/PR 到手撕 AUC 与 GAUC

模型训练完并输出了预测概率 $`\hat{p} \in (0, 1)`$ 后，**到底怎么衡量模型在真实业务里的好坏**？原书前四章默认以“分类准确率”（Accuracy）说事，但在搜索、广告、推荐、金融风控与医疗筛查等真实算法岗面试中，只谈准确率是一票否决级的盲区。

### 4.1 为什么准确率会失灵：混淆矩阵、查准率（Precision）、查全率（Recall）与 $`F_1`$

设想你在做信用卡盗刷实时拦截或罕见肿瘤筛查，每 $`1000`$ 笔交易中只有 $`1`$ 笔真实盗刷（正例率 $`0.1\%`$）。此时写一行死代码“永远预测全员正常（`0`）”，**准确率立刻高达 $`99.9\%`$**，但业务价值彻底归零（漏掉了 $`100\%`$ 的盗刷犯）。此外，逻辑回归输出的是连续概率 $`\hat{p}`$，强行卡死 $`\tau = 0.5`$ 作为硬阈值会把“模型自身的排序区分能力”和“业务阈值选取策略”混为一谈。

固定任意判别阈值 $`\tau`$（$`\hat{p} \ge \tau`$ 判为正类，否则判为负类），所有测试样本落入 **$`2 \times 2`$ 混淆矩阵**（Confusion Matrix）的四个格子：
- **真正例 `TP`**（True Positive）：真实为正、预测也为正（成功抓获的盗刷）；
- **假正例 `FP`**（False Positive）：真实为负、误报为正（把正常消费误封卡，即“误报 / 冤假错案”）；
- **假反例 `FN`**（False Negative）：真实为正、漏判为负（放跑了真实盗刷，即“漏报”）；
- **真反例 `TN`**（True Negative）：真实为负、预测也为负（正常放行的良民）。

为了剥离庞大基数 `TN` 带来的虚假繁荣，工业界定义了这一对天然存在跷跷板权衡的核心指标：

$$
\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}} \quad (\text{查准率：报警抓出的人里，真坏人占多少}), \qquad \mathrm{Recall} = \mathrm{TPR} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}} \quad (\text{查全率：所有真坏人里，抓出了多少})
$$

- **查准与查全的业务权衡**：若把阈值 $`\tau`$ 调高到 $`0.95`$（极度谨慎才开枪），误报 `FP` 极少，**查准率高但查全率低**（适合重要邮件防误删、首页强曝光推荐）；若把阈值 $`\tau`$ 调低到 $`0.05`$（宁可错杀不可放过），漏报 `FN` 极少，**查全率高但查准率低**（适合癌症初筛、高危欺诈召回）。
- **为什么综合指标 $`F_1`$ 用调和平均而非算术平均**：若一个无脑模型把所有人全判为正类，则 $`\mathrm{Recall} = 1.0`$，$`\mathrm{Precision} = 0.001`$。算术平均会给出 $`(1 + 0.001)/2 \approx 0.5005`$ 的及格假象；而**调和平均** $`F_1 = \frac{2}{\frac{1}{P} + \frac{1}{R}} = \frac{2 P R}{P + R}`$ 由短板主导，算出 $`F_1 \approx 0.002`$ 精准判死刑（更一般地，更看重查全率 $`\beta`$ 倍时使用 $`F_\beta = \frac{(1+\beta^2)PR}{\beta^2 P + R}`$）。

### 4.2 扫描全阈值：为什么极度不平衡场景下 ROC 稳定而 PR 极其敏感

既然单一阈值 $`\tau`$ 只能看到一个切面，我们将阈值 $`\tau`$ 从 $`+\infty`$（全判负）连续扫到 $`-\infty`$（全判正），便能画出两条完整刻画模型全局能力的曲线：
1. **ROC 曲线**（Receiver Operating Characteristic）：横轴为**假正例率** $`\mathrm{FPR} = \frac{\mathrm{FP}}{\mathrm{FP} + \mathrm{TN}}`$（所有真负例中被误报的比例），纵轴为**真正例率** $`\mathrm{TPR} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}`$（即 Recall）。阈值从高到低扫描时，曲线从左下角 $`(0, 0)`$ 单调递增走向右上角 $`(1, 1)`$，越靠近左上角 $`(0, 1)`$ 说明模型越能在极低误报下实现高召回；纯随机盲猜对应对角虚线 $`\mathrm{TPR} = \mathrm{FPR}`$。
2. **PR 曲线**（Precision-Recall Curve）：横轴为 `Recall`，纵轴为 `Precision`，越靠近右上角 $`(1, 1)`$ 越优；纯随机盲猜对应水平线 $`\mathrm{Precision} = \frac{M}{M + N_-}`$（等于数据集整体正例率）。

<p align="center">
  <img src="../assets/figures/ch04_roc_pr_imbalance_and_auc_ranksum.png" width="94%" alt="样本平衡1比1与极度不平衡1比50下ROC曲线不变性与PR曲线敏感性实测对比图" />
  <br/>
  <sub><b>图 4.3</b>：保持正负类各自打分分布完全不变，仅将负样本数量扩大 50 倍（1:1 变 1:50）：左栏 ROC 曲线几乎完全重合，右栏 PR 曲线查准率大幅下坠</sub>
</p>

> [!WARNING]
> **【大厂面试必考辨析：为什么样本极度不平衡时 ROC-AUC 依然很好看，线上却被误报淹没】**  
> 仔细观察**图 4.3**的实测对比与分母结构：
> - **ROC 的类别比例不变性**：$`\mathrm{TPR} = P(\hat{s} \ge \tau \mid y = 1)`$ 完全在**正样本内部**算比例，$`\mathrm{FPR} = P(\hat{s} \ge \tau \mid y = 0)`$ 完全在**负样本内部**算比例。当负样本数量扩大 $`50`$ 倍（而负样本打分分布不变）时，`FP` 和 `TN` 同步扩大约 $`50`$ 倍，分子分母同乘 $`50`$ 约掉，**ROC 曲线与 ROC-AUC 几乎纹丝不动**（图 4.3 左栏从 `0.856` 到 `0.852`）。这使 ROC-AUC 非常适合**跨不同时段、不同正负比测试集稳定评估模型本身的相对排序能力**。
> - **PR 对正负比例的高度敏感性**：$`\mathrm{Precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}`$ 的分母把**正类 `TP` 与负类 `FP` 直接混加在一起**。假设正样本 $`600`$ 条、负样本 $`30000`$ 条（$`1:50`$），即便模型在某阈值下达成很漂亮的 $`\mathrm{TPR} = 0.70`$（抓出 $`420`$ 个正例）且 $`\mathrm{FPR} = 0.10`$，那 $`10\%`$ 的误报率乘上庞大的 $`30000`$ 负样本基数，也会瞬间涌出 **$`3000`$ 个假阳性 `FP`**，把查准率冲垮至 $`420 / (420 + 3000) \approx 12.3\%`$（图 4.3 右栏 `PR-AUC` 从 `0.845` 骤降至 `0.150`）。因此**在罕见正例风控、反作弊、医疗预警中，必须同时监控 `PR-AUC`**。

### 4.3 AUC 的概率排序物理意义与 $`O(N \log N)`$ 秩和法零跳步推导（高频手撕题）

**AUC**（Area Under the ROC Curve）在几何上定义为 ROC 曲线下方的积分面积 $`\int_0^1 \mathrm{TPR}(\mathrm{FPR})\,d\mathrm{FPR} \in [0, 1]`$（完美排序为 $`1.0`$，随机盲猜为 $`0.5`$，完全排反为 $`0.0`$）。但在算法岗面试中，考官真正要求你脱口而出并现场手撕的，是它的**成对排序概率物理意义**与 **$`O(N\log N)`$ 秩和闭式解**。

> [!IMPORTANT]
> **【零跳步推导：从 AUC 面积积分到成对概率意义，再到 $`O(N\log N)`$ 秩和法公式】**
> 1. **成对排序概率物理意义**：设正类样本打分随机变量为 $`s^+`$（共 $`M`$ 条），负类样本打分为 $`s^-`$（共 $`N_-`$ 条，总样本数 $`N = M + N_-`$）。连续情形下 $`\mathrm{TPR}(\tau) = P(s^+ > \tau)`$，$`\mathrm{FPR}(\tau) = P(s^- > \tau)`$（当 $`\tau`$ 从 $`+\infty`$ 降至 $`-\infty`$ 时 $`\mathrm{FPR}`$ 从 $`0`$ 增至 $`1`$，且 $`d\mathrm{FPR}(\tau) = f_{s^-}(\tau)(-d\tau)`$），积分面积恰为：
>
> $$
> \mathrm{AUC} = \int_{-\infty}^{+\infty} P(s^+ > \tau)\,f_{s^-}(\tau)\,d\tau = \mathbb{E}_{s^-}\left[P(s^+ > s^- \mid s^-)\right] = P(s^+ > s^-)
> $$
>
>    离散有限样本存在并列同分（Tie，即 $`s^+ = s^-`$，对应 ROC 曲线走出斜线段梯形面积）时，严格等价于：**从正样本集中随机抽一条、从负样本集中随机抽一条，正样本得分大于负样本记 $`1`$ 分、相等记 $`0.5`$ 分、小于记 $`0`$ 分的数学期望**：
>
> $$
> \mathrm{AUC} = \frac{1}{M \cdot N_-} \sum_{i \in \mathcal{I}^+} \sum_{j \in \mathcal{I}^-} \left(\mathbb{I}[s_i > s_j] + \frac{1}{2}\mathbb{I}[s_i = s_j]\right)
> $$
>
> 2. **化 $`O(M \cdot N_-)`$ 双重循环为 $`O(N \log N)`$ 秩和公式**（Mann-Whitney U 统计量）：若百万样本直接两两比较需 $`10^{12}`$ 次运算会超时。我们将全体 $`N = M + N_-`$ 条样本按打分**从小到大升序排列**，依次赋予名次（秩次 Rank）$`1, 2, \dots, N`$：
>    - **先看无同分情形**：设排序后 $`M`$ 个正样本由小到大依次处在总榜的第 $`r_1 < r_2 < \dots < r_M`$ 名。
>      - 对排在最前面的第 $`1`$ 个正样本（总榜第 $`r_1`$ 名）：它前面共有 $`r_1 - 1`$ 条样本，且**全部都是负样本**，故它击败了 $`r_1 - 1`$ 个负样本；
>      - 对第 $`2`$ 个正样本（总榜第 $`r_2`$ 名）：它前面共有 $`r_2 - 1`$ 条样本，其中包含第 $`1`$ 个正样本，其余 **$`r_2 - 2`$ 条全是负样本**；
>      - 依此类推，对第 $`k`$ 个正样本（总榜第 $`r_k`$ 名）：它前面恰有 $`k - 1`$ 个正样本，故它严格击败了 **$`(r_k - 1) - (k - 1) = r_k - k`$ 个负样本**。
>    - 把全部 $`M`$ 个正样本击败的负样本总数加起来，利用等差数列求和 $`\sum_{k=1}^M k = \frac{M(M+1)}{2}`$，一步到位：
>
> $$
> \sum_{k=1}^{M} (r_k - k) = \sum_{k=1}^{M} r_k - \frac{M(M + 1)}{2} \implies \mathrm{AUC} = \frac{\sum_{i \in \mathcal{I}^+} \mathrm{rank}_i - \frac{M(M + 1)}{2}}{M \cdot N_-}
> $$
>
>    - **再证并列同分赋“平均秩”为何完美等价于同分计 $`0.5`$**：设某段同分区间占据名次 $`L, L+1, \dots, R`$，内含 $`a`$ 个正样本与 $`b`$ 个负样本（$`a + b = R - L + 1`$）。若统一赋予它们平均秩 $`\bar{r} = \frac{L + R}{2}`$，这 $`a`$ 个正样本贡献的秩和为 $`a \cdot \frac{L + R}{2}`$；对比把这 $`a`$ 个正样本全排在该段最前（贡献 $`\sum_{t=0}^{a-1}(R - t) = aR - \frac{a(a-1)}{2}`$，多算了 $`ab`$ 对同分正负全胜）与全排在最后（贡献 $`aL + \frac{a(a-1)}{2}`$，同分正负全败计 $`0`$），两者的算术平均值恰为 $`\frac{1}{2}[a(L+R)] = a \cdot \frac{L+R}{2}`$，正好给该区间内全部 $`a \cdot b`$ 对同分正负样本每对精准计入 **$`0.5`$ 分**。

**核心推论（排序不变性与校准解耦）**：因为 AUC 只依赖样本打分的相对名次，**对全体预测概率做任意严格单调递增变换（例如全部乘以 $`0.1`$ 或全部开平方），`AUC` 百分之百保持不变**；但此时交叉熵 `LogLoss` 会剧烈恶化，且在依赖真实概率绝对值的搜广推广告竞价 `eCPM = pCTR × Bid` 中会直接导致出价崩溃。

### 4.4 搜广推工业核心指标 `GAUC` 与样本极度不平衡工程对策

1. **为什么推荐与广告精排必须看分用户 `GAUC`**（Group AUC）：
   假设系统里有两位用户：**活跃用户 A** 平时爱点击，模型给他推的两个商品打分为“未点击 `0.88`、点击 `0.82`”（**完全排反**，组内 `AUC = 0.0`）；**高冷用户 B** 极少点击，模型给他推的两个商品打分为“未点击 `0.16`、点击 `0.11`”（**也完全排反**，组内 `AUC = 0.0`）。显然模型对每位用户的个性化商品排序全都做反了。然而若把 4 条曝光混在一起算全局 `AUC`：用户 A 的点击（`0.82`）击败了用户 B 的未点击（`0.16`），全局 `AUC` 竟然虚高涨到了 `0.25`（多用户下甚至能涨到 `0.75` 以上，因为模型只记住了“谁是活跃用户”，却完全不会排商品）。  
   为消除这种**跨用户辛普森悖论**，工业界采用按用户分组计算组内 `AUC_u` 再按用户曝光数（或点击数）$`w_u`$ 加权平均的 **GAUC**（自动剔除曝光全正或全负无法形成正负对的用户集合 $`\mathcal{U}_{\mathrm{valid}}`$）：

$$
\mathrm{GAUC} = \frac{\sum_{u \in \mathcal{U}_{\mathrm{valid}}} w_u \cdot \mathrm{AUC}_u}{\sum_{u \in \mathcal{U}_{\mathrm{valid}}} w_u}
$$

2. **样本极度不平衡的三大工业标准对策与负采样概率校准公式**：
   - **策略一（评估与阈值层）**：摒弃 `Accuracy` 与默认 $`0.5`$ 阈值，联合监控 `ROC-AUC + PR-AUC + GAUC`，根据业务误报成本与漏报成本在验证集 PR 曲线上标定最优工作阈值 $`\tau^{\ast}`$。
   - **策略二（损失加权层）**：对稀有正样本赋予更高损失权重，或采用难例挖掘型损失（如 `Focal Loss`，自动压低海量简单负样本的梯度比重）。
   - **策略三（负样本下采样 + 线上贝叶斯概率校准，大厂 CTR 一面高频真题）**：当正负样本比达 $`1 : 100`$ 时，训练阶段常**保留全部正样本，仅以保留比例 $`r \in (0, 1)`$ 随机抽取负样本**以节约 $`90\%`$ 算力。但下采样人为抬高了训练集正例先验，使训出的模型预测值 $`p_{\mathrm{train}}(x)`$ 严重高估真实点击率。设真实分布下正负条件似然比为 $`\mathrm{Odds}_{\mathrm{true}}(x) = \frac{P_{\mathrm{true}}(y=1 \mid x)}{P_{\mathrm{true}}(y=0 \mid x)}`$, 下采样仅把负样本出现频次乘以了因子 $`r`$，故训练集上的后验几率比变为：

$$
\frac{p_{\mathrm{train}}(x)}{1 - p_{\mathrm{train}}(x)} = \frac{P_{\mathrm{true}}(y = 1 \mid x)}{r \cdot P_{\mathrm{true}}(y = 0 \mid x)} = \frac{1}{r} \cdot \frac{p_{\mathrm{true}}(x)}{1 - p_{\mathrm{true}}(x)}
$$

   将 $`r`$ 乘到左边反解 $`p_{\mathrm{true}}(x)`$，即得工业界线上部署必做的**负采样概率还原公式**：

$$
p_{\mathrm{true}}(x) = \frac{p_{\mathrm{train}}(x)}{p_{\mathrm{train}}(x) + \frac{1 - p_{\mathrm{train}}(x)}{r}}
$$

   更妙的是，对上面的几率比等式两边取自然对数：$`z_{\mathrm{true}}(x) = \ln\frac{p_{\mathrm{true}}}{1-p_{\mathrm{true}}} = \ln\frac{p_{\mathrm{train}}}{1-p_{\mathrm{train}}} + \ln r = z_{\mathrm{train}}(x) + \ln r`$——**在逻辑回归或深度 CTR 网络的最后一层线性打分上，只需给截距偏置项 $`\theta_0`$ 加上常数 $`\ln r`$（因 $`r < 1`$，即减去一个正数），无需重训即可在零额外耗时下完美恢复真实校准概率**。

---

## 五、 零门槛保姆级 `NumPy` 手撕代码

> [!NOTE]
> **【本节代码四大零基础必懂算子与维度防坑词典】**
> 1. **`np.max(logits, axis=1, keepdims=True)`**：`logits` 形状为 `(n, k)`，`axis=1` 沿每行跨 `k` 个类别找最大值；**`keepdims=True` 锁死结果形状为 `(n, 1)`**——若漏写则会退化为一维 `(n,)`，导致后续 `logits - row_max` 因右对齐规则 `(n, k)` vs `(n,)` 报 `ValueError` 崩溃。
> 2. **高级整数花式索引 `log_probs[np.arange(n), y_idx]`**：`np.arange(n)` 生成行号 `[0, 1, ..., n-1]`，`y_idx` 存放每条样本的真实类别列号 `[y_0, y_1, ..., y_{n-1}]`，配对后一次性抽出全部 `n` 条样本在真实类别上的对数概率，输出形状 `(n,)`；同理 `Y_onehot[np.arange(n), y_idx] = 1.0` 一行完成独热编码构造。
> 3. **`np.argsort(y_score, kind="mergesort")`**：返回的是**把数组从小到大排好序所需的原始下标序列**（切记：`argsort` 返回的不是每个样本的名次 `rank`，把 `argsort` 直接当成 `rank` 代入公式是面试手撕 AUC 头号高频错误）。
> 4. **双指针扫描 `[left, right)` 赋平均秩**：当 `sorted_scores[left:right]` 相等时，它们占据的 1-based 名次从 `left + 1` 到 `right`，首尾相加除以 `2` 即得平均秩 `0.5 * ((left + 1) + right)`。

完整可运行实验脚本（含极端输入 $`\pm 1000`$ 测试、数值梯度校验、三分类训练、手撕 AUC 与暴力定义精确对拍、GAUC 与负采样校准）位于 [`code/day04_softmax_glm_and_auc.py`](../code/day04_softmax_glm_and_auc.py)：

```python
import numpy as np


def softmax_stable(logits):
    """利用 Max-Shift 平移不变性实现防上溢批量 Softmax：输入 (n, k) -> 输出 (n, k)。"""
    logits = np.asarray(logits, dtype=np.float64)
    row_max = np.max(logits, axis=1, keepdims=True)          # Shape: (n, 1)
    exp_vals = np.exp(logits - row_max)                      # 指数均 <= 0，Shape: (n, k)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def softmax_ce_loss_and_grad(X_aug, y_idx, Theta, reg_lambda=0.0):
    """基于 Log-Sum-Exp 的多分类交叉熵损失与矩阵梯度（不惩罚第 0 行截距）。"""
    n, d_aug = X_aug.shape
    k = Theta.shape[1]
    logits = X_aug @ Theta                                   # Shape: (n, k)

    row_max = np.max(logits, axis=1, keepdims=True)          # Shape: (n, 1)
    lse = row_max + np.log(np.sum(np.exp(logits - row_max), axis=1, keepdims=True))
    log_probs = logits - lse                                 # Shape: (n, k)

    data_loss = -float(np.mean(log_probs[np.arange(n), y_idx]))
    reg_loss = 0.5 * reg_lambda * float(np.sum(Theta[1:, :] ** 2))

    probs = np.exp(log_probs)                                # Shape: (n, k)
    Y_onehot = np.zeros((n, k), dtype=np.float64)
    Y_onehot[np.arange(n), y_idx] = 1.0

    I_reg = np.eye(d_aug, dtype=np.float64)
    I_reg[0, 0] = 0.0
    grad = (X_aug.T @ (probs - Y_onehot)) / n + reg_lambda * (I_reg @ Theta)
    return data_loss + reg_loss, grad


def compute_auc_rank_sum(y_true, y_score):
    """O(N log N) 秩和法手撕 ROC-AUC（支持并列同分平均秩与全正/全负边界拦截）。"""
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    n_total = len(y_true)
    m_pos = int(np.sum(y_true == 1.0))
    n_neg = n_total - m_pos
    if m_pos == 0 or n_neg == 0:
        return None

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_labels = y_true[order]

    ranks = np.empty(n_total, dtype=np.float64)
    left = 0
    while left < n_total:
        right = left + 1
        while right < n_total and sorted_scores[right] == sorted_scores[left]:
            right += 1
        ranks[left:right] = 0.5 * ((left + 1) + right)       # 并列区间赋 1-based 平均秩
        left = right

    pos_rank_sum = float(np.sum(ranks[sorted_labels == 1.0]))
    return float((pos_rank_sum - m_pos * (m_pos + 1) / 2.0) / (m_pos * n_neg))
```

---

## 六、 Day 04 随堂水平检验习题

### 第 1 题（直觉与费曼复述题）
- **(1)** 在正负样本比例为 $`1 : 100`$ 的金融反欺诈或罕见病筛查任务中，为什么“分类准确率”（Accuracy）会彻底失效，甚至连 `ROC-AUC` 高达 `0.92` 时上线后报警队列里仍可能充斥着大量误报？此时为什么必须联合观察 **PR 曲线**？
- **(2)** 在搜广推点击率（CTR）预估模型上线前，某同学不小心把模型输出的全部预测概率统一乘以了 $`0.2`$。请问测试集上的全局 **`AUC`**、交叉熵 **`LogLoss`** 以及广告竞价出价 **`eCPM = pCTR × Bid`** 分别会发生什么变化？此外，为什么推荐系统精排除了全局 `AUC` 之外还必须核心考核分用户的 **`GAUC`**？

### 第 2 题（核心公式无跳步推导题）
- **(1)** 设门店每小时到客数 $`y \in \{0, 1, 2, \dots\}`$ 服从均值参数为 $`\lambda > 0`$ 的**泊松分布**：$`p(y; \lambda) = \frac{\lambda^y e^{-\lambda}}{y!}`$。请将其零跳步改写为指数族标准形式 $`b(y)\exp(\eta T(y) - a(\eta))`$，明确写出 $`b(y)`$、$`T(y)`$、自然参数 $`\eta`$ 与对数配分函数 $`a(\eta)`$（用 $`\eta`$ 表示）；通过求导验证 $`a'(\eta) = \mathbb{E}[y] = \lambda`$、$`a''(\eta) = \mathrm{Var}[y] = \lambda`$；最后在 GLM 线性设计 $`\eta = \theta^\top x`$ 下写出泊松回归的预测假设函数 $`h_\theta(x)`$ 以及 $`n`$ 条独立样本平均负对数似然损失 $`J(\theta)`$ 的一阶梯度矩阵公式。
- **(2)** 对单条样本的多分类交叉熵损失 $`\ell_{\mathrm{ce}}(t, y) = -\ln \frac{\exp(t_y)}{\sum_{j=1}^k \exp(t_j)}`$（其中 $`t = (t_1, \dots, t_k)^\top`$，真实标签 $`y \in \{1, \dots, k\}`$），请零跳步分 $`i = y`$ 与 $`i \neq y`$ 两种情形推导偏导数 $`\frac{\partial \ell_{\mathrm{ce}}(t, y)}{\partial t_i}`$，并说明若将所有打分同时加上常数 $`c`$（即 $`t_j \leftarrow t_j + c`$），损失值与梯度是否会发生变化。

### 第 3 题（`NumPy` 代码排错与手撕实战题）
下面这段初学者编写的“批量 Softmax 概率计算 + 秩和法求 AUC”代码共 10 行，其中隐藏着 **3 处极其高频的致命 Bug**（分别涉及广播维度报错、把 `argsort` 误当成样本名次 `rank` 且漏掉同分平均秩、以及边界除零风险）。请逐一指出错误所在行与错误原因，并写出修复后的完整正确代码：

```python
def buggy_softmax(logits):
    # 已知输入 logits 形状为 (n, k)
    m = np.max(logits, axis=1)                                # 第 1 行
    e = np.exp(logits - m)                                    # 第 2 行
    return e / np.sum(e, axis=1)                              # 第 3 行


def buggy_auc(y_true, y_score):
    # 已知 y_true 取值 {0, 1} 形状为 (N,), y_score 形状为 (N,)
    M = np.sum(y_true == 1)                                   # 第 4 行
    N_neg = np.sum(y_true == 0)                               # 第 5 行
    ranks = np.argsort(y_score) + 1                           # 第 6 行
    pos_rank_sum = np.sum(ranks[y_true == 1])                 # 第 7 行
    return (pos_rank_sum - M * (M + 1) / 2) / (M * N_neg)     # 第 8 行
```

### 第 4 题（算法岗面试真题场景追问）
某广告点击率预估业务原始日志的正负样本比例为 $`1 : 100`$（真实平均点击率约为 $`1\%`$）。为降低训练开销，工程师保留全部正样本，对负样本按保留率 $`r = 0.1`$ 做随机下采样，使训练集正负比变为 $`1 : 10`$，并训练出逻辑回归模型 $`p_{\mathrm{train}}(x) = \sigma(\theta_{\mathrm{train}}^\top x)`$。
- **(1)** 若不作任何校准直接拿 $`p_{\mathrm{train}}(x)`$ 上线参与实时竞价出价 `eCPM = pCTR × Bid`，会引发什么直接的业务损失？
- **(2)** 请从贝叶斯后验几率比（Odds）出发，零跳步推导出线上真实点击率校准公式 $`p_{\mathrm{true}}(x) = \frac{p_{\mathrm{train}}(x)}{p_{\mathrm{train}}(x) + (1 - p_{\mathrm{train}}(x))/r}`$；并证明如果直接在模型线性打分 `Logit` 层修正，只需对训练好的哪个参数做怎样的常数加减即可一步完成精确校准。

<details>
<summary><b>点击展开：Day 04 答卷批改与标准解析归档栏</b></summary>

<br/>

> 本日随堂习题正待提交作答；等你发送文字或手写照片批改后，4 道题的完整零跳步标准解答、错因精准诊断与你的手写答卷原图将自动折叠归档于此，供日后复习随时展开核对。

</details>

---

<div align="center">

[← 上一节：Day 03 逻辑回归、感知机与二阶牛顿法](01_Day03_逻辑回归、感知机与二阶牛顿法.md) · [本章目录（第 02 章）](README.md) · [返回仓库首页](../README.md)

</div>
