<div align="center">

[← 上一章：第 05 章 树模型与集成学习](../第05章_树模型与集成学习/) · [返回仓库总目录](../README.md) · [下一章：第 07 章 无监督聚类、降维与变分生成模型 →](../第07章_无监督聚类、降维与变分生成模型/)

# 第 06 章 · 深度学习基础与 PyTorch 核心架构

**覆盖排期：Day 15 – Day 17（共 3 节完整讲义，含 PyTorch 零基础平滑过渡课）** · **当前状态：待开启**

</div>

---

本章实现从手工特征与 `NumPy` 向自动表征学习与 `PyTorch` 的平滑跨越，覆盖**多层感知机与现代激活函数（ReLU / GELU / SwiGLU）、`PyTorch` 自动求导四步闭环、残差连接（ResNet）、归一化层（BatchNorm vs LayerNorm / RMSNorm）、模块化反向传播算子与现代优化器演进（SGD → Momentum → RMSProp → Adam → AdamW）**：

| 小节序号 | 规划每日讲义文件 | 核心推导与手撕代码产出 |
| :---: | :--- | :--- |
| **01 (Day 15)** | *01_Day15_表征学习MLP、现代激活函数与PyTorch破冰.md* | 激活函数防梯度消失演进、`Tensor/autograd/nn.Module` 专讲；手写 `SwiGLU` 训练闭环 |
| **02 (Day 16)** | *02_Day16_现代深度三大支柱：ResNet、LN与RMSNorm及卷积.md* | 残差梯度高速路、`LayerNorm` 参数尺度不变性证明；纯张量手撕 `LayerNorm / RMSNorm` |
| **03 (Day 17)** | *03_Day17_模块化反向传播算子与现代优化器AdamW演进.md* | 数学列向量与代码行主序转置法则、解耦权重衰减机理；手撕反向传播与 `AdamW` |
