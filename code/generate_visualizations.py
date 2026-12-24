"""
全书高清科学可视化与居中对称原理框架图生成器（300 DPI，出版级学术配色）
生成目录：assets/figures/
运行方式：python code/generate_visualizations.py
"""
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ==================== 全局学术视觉与字体规范 ====================
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 260

# 柔和舒适的北欧学术色板（与 LaTeX master_book.tex 严格对齐）
C_NAVY = "#1E3A8A"       # 深海蓝（主标题/核心模型）
C_BLUE = "#2563EB"       # 皇家蓝（主曲线/逻辑回归）
C_LIGHT_BLUE = "#EFF6FF" # 浅蓝底
C_TEAL = "#0F766E"       # 翡翠青（直觉/收敛成功）
C_GREEN = "#059669"      # 森林绿
C_LIGHT_GREEN = "#ECFDF5"
C_AMBER = "#D97706"      # 琥珀橙（对比基线/面试追问）
C_DARK_AMBER = "#B45309"
C_LIGHT_AMBER = "#FFFBEB"
C_RED = "#DC2626"        # 珊瑚红（异常点/梯度死锁/错因警示）
C_LIGHT_RED = "#FEF2F2"
C_VIOLET = "#7C3AED"     # 紫罗兰（二阶泰勒抛物碗/概率分布）
C_LIGHT_VIOLET = "#F5F3FF"
C_SLATE = "#334155"      # 深岩灰（正文文本）
C_MUTED = "#64748B"      # 辅助灰
C_BORDER = "#CBD5E1"     # 边框灰
C_GRID = "#E2E8F0"       # 网格浅灰
C_BG = "#F8FAFC"         # 画布柔白底
C_CARD = "#FFFFFF"       # 卡片纯白底

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT_DIR, "assets", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def add_outer_card(fig, pad=0.008):
    """在整张画布最外圈绘制严格左右对称的圆角卡片边框，确保嵌入 Markdown/PDF 时绝对居中对称。"""
    rect = FancyBboxPatch(
        (pad, pad),
        1.0 - 2 * pad,
        1.0 - 2 * pad,
        boxstyle="round,pad=0.006,rounding_size=0.018",
        transform=fig.transFigure,
        facecolor=C_CARD,
        edgecolor=C_BORDER,
        linewidth=1.4,
        zorder=-10,
    )
    fig.patches.append(rect)


def style_axis(ax, title="", xlabel="", ylabel=""):
    """统一美化科学坐标轴。"""
    ax.set_facecolor(C_BG)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#94A3B8")
        ax.spines[spine].set_linewidth(1.0)
    ax.grid(True, linestyle="--", linewidth=0.7, color=C_GRID, alpha=0.9)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=10, color=C_SLATE, labelpad=6)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=10, color=C_SLATE, labelpad=6)
    ax.tick_params(colors=C_SLATE, labelsize=9)


def draw_box(ax, cx, cy, w, h, title, subtitle="", fc=C_LIGHT_BLUE, ec=C_BLUE, tc=C_NAVY, fs=10.5, sub_fs=8.8, lw=1.5):
    """在示意图画布以中心坐标 (cx, cy) 绘制严格对称居中的圆角节点框。"""
    box = FancyBboxPatch(
        (cx - w / 2, cy - h / 2),
        w,
        h,
        boxstyle="round,pad=0.007,rounding_size=0.020",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        n_lines = subtitle.count("\n") + 1
        title_offset = h * (0.30 if n_lines >= 4 else (0.24 if n_lines == 3 else 0.19))
        sub_offset = h * (0.09 if n_lines >= 4 else (0.13 if n_lines == 3 else 0.17))
        ax.text(cx, cy + title_offset, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)
        ax.text(cx, cy - sub_offset, subtitle, ha="center", va="center", fontsize=sub_fs, color=C_SLATE, zorder=4, linespacing=1.35)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color=C_NAVY, lw=1.6, style="-|>", rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=f"{style},head_length=6,head_width=3.8",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=2,
    )
    ax.add_patch(arr)


def save_clean(fig, filename):
    path = os.path.join(OUT_DIR, filename)
    fig.savefig(path, facecolor="white", bbox_inches=None)
    plt.close(fig)
    print(f"Saved: {filename}")


# ==================== 1. 仓库门户顶部对称横幅 ====================
def make_hero_banner():
    fig = plt.figure(figsize=(12, 3.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    bg = FancyBboxPatch(
        (0.01, 0.03), 0.98, 0.94,
        boxstyle="round,pad=0.01,rounding_size=0.035",
        facecolor="#0F172A", edgecolor="#1E3A8A", linewidth=2.0
    )
    ax.add_patch(bg)

    # 对称几何等高线装饰（左右完全镜像对称）
    theta = np.linspace(0, 2 * np.pi, 200)
    for r, alpha in [(0.14, 0.14), (0.22, 0.10), (0.31, 0.07)]:
        ax.plot(0.11 + r * 0.65 * np.cos(theta), 0.50 + r * 1.35 * np.sin(theta), color="#38BDF8", alpha=alpha, lw=1.3)
        ax.plot(0.89 + r * 0.65 * np.cos(theta), 0.50 + r * 1.35 * np.sin(theta), color="#38BDF8", alpha=alpha, lw=1.3)

    ax.text(0.50, 0.78, "STANFORD CS229 (2026 EDITION)  ·  35-DAY FULL-STACK SPRINT",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color="#38BDF8")
    ax.text(0.50, 0.57, "机器学习 35 天冲刺算法岗全栈讲义",
            ha="center", va="center", fontsize=24, fontweight="bold", color="#F8FAFC")
    ax.text(0.50, 0.37, "大模型 LLM 与生成式 AI 底座   ·   搜广推与 GBDT 树模型工业底座",
            ha="center", va="center", fontsize=12, color="#CBD5E1")

    pills = [
        (0.20, "自包含因果脉络精讲", "#1E3A8A", "#93C5FD"),
        (0.40, "零跳步严密数学推导", "#064E3B", "#6EE7B7"),
        (0.60, "保姆级 NumPy / PyTorch 手撕", "#78350F", "#FCD34D"),
        (0.80, "分章 MD + 单本总宝典 PDF", "#4C1D95", "#DDD6FE"),
    ]
    for cx, label, fc, ec in pills:
        pill = FancyBboxPatch(
            (cx - 0.088, 0.11), 0.176, 0.13,
            boxstyle="round,pad=0.006,rounding_size=0.04",
            facecolor=fc, edgecolor=ec, linewidth=1.1
        )
        ax.add_patch(pill)
        ax.text(cx, 0.175, label, ha="center", va="center", fontsize=9.2, fontweight="bold", color="#F8FAFC")

    save_clean(fig, "repo_hero_banner.png")


# ==================== 2. Day 00 双底座五周演进全景架构图 ====================
def make_ch00_roadmap():
    fig = plt.figure(figsize=(12, 5.4))
    add_outer_card(fig)
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.93, "35 天机器学习全栈双底座进阶架构图（CS229 2026 主干 + 五大工业盲区补齐）",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=C_NAVY)
    ax.text(0.50, 0.875, "统一数学灵魂：概率分布假设  →  正则化极大似然 / 变分下界  →  一阶随机梯度与二阶曲率优化",
            ha="center", va="center", fontsize=9.8, color=C_MUTED)

    # 上排三周共同底座（严格三等分对称：cx = 0.18, 0.50, 0.82）
    draw_box(
        ax, 0.18, 0.66, 0.28, 0.24,
        "第 1 周（Day 01–07）数学与监督基石",
        "矩阵微积分 · 正定二次型 · 线性回归\n逻辑回归与牛顿法 · Softmax & GLM\n[盲区1] ROC/AUC 手撕 · GDA · 朴素贝叶斯",
        fc=C_LIGHT_BLUE, ec=C_BLUE, tc=C_NAVY
    )
    draw_box(
        ax, 0.50, 0.66, 0.28, 0.24,
        "第 2 周（Day 08–14）核方法与树模型皇冠",
        "核技巧 Kernel · SVM 对偶与 KKT\n偏差方差与双下降 · MAP 与 L1/L2 正则\n[盲区2] CART / 随机森林 / XGBoost / LightGBM",
        fc=C_LIGHT_AMBER, ec=C_AMBER, tc=C_DARK_AMBER
    )
    draw_box(
        ax, 0.82, 0.66, 0.28, 0.24,
        "第 3 周（Day 15–20）深度学习与隐变量",
        "[盲区3] PyTorch 零基础破冰与 AdamW\nSwiGLU · ResNet · LayerNorm / RMSNorm\nK-Means++ · GMM · EM / ELBO / VAE · PCA",
        fc=C_LIGHT_GREEN, ec=C_GREEN, tc=C_TEAL
    )
    draw_arrow(ax, 0.325, 0.66, 0.355, 0.66, color=C_NAVY, lw=1.8)
    draw_arrow(ax, 0.645, 0.66, 0.675, 0.66, color=C_NAVY, lw=1.8)

    # 下排双底座并进与收官（严格左右镜像对称：cx = 0.27, 0.73）
    draw_box(
        ax, 0.27, 0.31, 0.40, 0.23,
        "第 4 周（Day 21–28）生成式大模型与搜广推立交桥",
        "Diffusion 扩散模型 · LoRA 低秩微调 · SimCLR & RAG\nBPE · Causal MHA · KV Cache · FlashAttention · GQA · MoE\n[盲区4] 旋转位置编码 RoPE  +  搜广推 DeepFM / DIN / MMoE",
        fc=C_LIGHT_VIOLET, ec=C_VIOLET, tc="#5B21B6"
    )
    draw_box(
        ax, 0.73, 0.31, 0.40, 0.23,
        "第 5 周（Day 29–35）强化学习、慢思考推理与实战闭环",
        "调序先修：MDP 贝尔曼方程 → REINFORCE & PPO 截断\n大模型慢思考 CoT · 可验证奖励 RLVR · DeepSeek-R1 GRPO\n[盲区5] RLHF 与 DPO 偏好对齐 · 双底座综合项目与模拟面",
        fc=C_LIGHT_RED, ec=C_RED, tc="#991B1B"
    )

    draw_arrow(ax, 0.82, 0.533, 0.38, 0.435, color=C_VIOLET, lw=1.6, rad=0.04)
    draw_arrow(ax, 0.50, 0.533, 0.27, 0.435, color=C_AMBER, lw=1.5, ls="--")
    draw_arrow(ax, 0.478, 0.31, 0.522, 0.31, color=C_NAVY, lw=1.8)

    # 底部居中交付闭环条
    draw_box(
        ax, 0.50, 0.09, 0.86, 0.10,
        "每日四步闭环交付：前日薄弱点复盘  →  自包含精讲与手撕代码  →  分层检验批改  →  同步 GitHub 分章 MD 与单本总宝典 PDF",
        "", fc=C_BG, ec=C_BORDER, tc=C_SLATE, fs=9.6, lw=1.2
    )

    save_clean(fig, "ch00_dual_track_roadmap.png")


# ==================== 3. Day 01 监督学习四要素与向量化坍缩框架 ====================
def make_ch01_framework():
    fig = plt.figure(figsize=(12, 4.9))
    add_outer_card(fig)
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.92, "监督学习四要素寻参闭环与设计矩阵向量化 Shape 流转图",
            ha="center", va="center", fontsize=13, fontweight="bold", color=C_NAVY)

    # 上半部分：四要素严格四等分居中 (cx = 0.15, 0.383, 0.617, 0.85)
    cxs = [0.15, 0.383, 0.617, 0.85]
    specs = [
        ("1. 训练集 D", "历史特征与标准答案\n" + r"$\{(x^{(i)}, y^{(i)})\}_{i=1}^n$", C_LIGHT_BLUE, C_BLUE, C_NAVY),
        (r"2. 假设函数 $h_\theta(x)$", "带可调旋钮的参数模板\n" + r"线性假设: $h_\theta(x) = \theta^\top x$", C_LIGHT_BLUE, C_BLUE, C_NAVY),
        (r"3. 标量损失 $J(\theta)$", "衡量预测与真值总体偏差\n必须坍缩为单个实数标量", C_LIGHT_AMBER, C_AMBER, C_DARK_AMBER),
        (r"4. 优化引擎 $\nabla_\theta J$", "计算同形状梯度矩阵/向量\n" + r"自动拧动旋钮 $\theta$ 逼近碗底", C_LIGHT_GREEN, C_GREEN, C_TEAL),
    ]
    for cx, (t, s, fc, ec, tc) in zip(cxs, specs):
        draw_box(ax, cx, 0.70, 0.184, 0.20, t, s, fc=fc, ec=ec, tc=tc, fs=10.2, sub_fs=8.6)

    for i in range(3):
        draw_arrow(ax, cxs[i] + 0.100, 0.70, cxs[i + 1] - 0.100, 0.70, color=C_NAVY, lw=1.7)

    # 反馈闭环箭头：从第4框底部回到第2框底部
    ax.plot([0.85, 0.85, 0.383, 0.383], [0.592, 0.50, 0.50, 0.585], color=C_GREEN, lw=1.7, ls="--")
    draw_arrow(ax, 0.383, 0.545, 0.383, 0.592, color=C_GREEN, lw=1.7)
    ax.text(0.616, 0.50, r"迭代反馈闭环：$\theta \leftarrow \theta - \alpha \nabla_\theta J(\theta)$（梯度与参数形状严格一致）",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color=C_TEAL,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_GREEN, lw=0.9))

    # 分隔虚线
    ax.plot([0.06, 0.94], [0.41, 0.41], color=C_GRID, lw=1.2, ls="--")
    ax.text(0.50, 0.36, "向量化矩阵打包流水线（告别 Python 慢循环，一次并行算出全量样本损失）",
            ha="center", va="center", fontsize=10.5, fontweight="bold", color=C_SLATE)

    # 下半部分：矩阵维度坍缩严格居中对称 (cx = 0.15, 0.38, 0.615, 0.85)
    draw_box(ax, 0.15, 0.185, 0.19, 0.195, "设计矩阵 X", "Shape: (n, d)\n" + r"每行一条样本 $(x^{(i)})^\top$", fc=C_LIGHT_BLUE, ec=C_BLUE, tc=C_NAVY, fs=10)
    ax.text(0.275, 0.185, "@", ha="center", va="center", fontsize=13.5, fontweight="bold", color=C_NAVY)
    draw_box(ax, 0.38, 0.185, 0.145, 0.195, r"参数向量 $\theta$", "Shape: (d, 1)\n待优化列向量", fc=C_LIGHT_AMBER, ec=C_AMBER, tc=C_DARK_AMBER, fs=10)
    draw_arrow(ax, 0.461, 0.185, 0.512, 0.185, color=C_NAVY, lw=1.6)
    draw_box(ax, 0.615, 0.185, 0.19, 0.195, "残差列向量 e", r"$e = X\theta - y$" + "\nShape: (n, 1)", fc=C_BG, ec=C_SLATE, tc=C_SLATE, fs=10)
    draw_arrow(ax, 0.718, 0.185, 0.748, 0.185, color=C_GREEN, lw=1.6)
    draw_box(ax, 0.85, 0.185, 0.19, 0.195, r"标量损失 $J(\theta)$", r"$J = \frac{1}{2n} e^\top e$" + "\nShape: () 单个实数", fc=C_LIGHT_VIOLET, ec=C_VIOLET, tc="#5B21B6", fs=10)

    save_clean(fig, "ch01_ml_closed_loop_framework.png")


# ==================== 4. Day 01 二次型几何地形与数值梯度 U 型误差 ====================
def make_ch01_quadratic_and_gradcheck():
    fig = plt.figure(figsize=(12.6, 4.3))
    add_outer_card(fig)
    fig.suptitle("Day 01 几何与数值核心：正定/半正定二次型等高线 vs 双精度数值梯度 U 型误差曲线",
                 fontsize=12.8, fontweight="bold", color=C_NAVY, y=0.94)

    # 严格三等分对称布局：left=0.06, right=0.96 -> 居中微调 left=0.065, right=0.955
    gs = fig.add_gridspec(1, 3, left=0.065, right=0.955, bottom=0.15, top=0.80, wspace=0.27)

    # Panel 1: 病态椭圆二次型与梯度正交
    ax1 = fig.add_subplot(gs[0, 0])
    style_axis(ax1, r"正定狭长椭圆 ($\kappa = 9$)：负梯度锯齿下山", r"参数 $\theta_1$", r"参数 $\theta_2$")
    t1 = np.linspace(-2.5, 2.5, 160)
    t2 = np.linspace(-2.5, 2.5, 160)
    T1, T2 = np.meshgrid(t1, t2)
    ang = np.deg2rad(28)
    U1 = np.cos(ang) * T1 + np.sin(ang) * T2
    U2 = -np.sin(ang) * T1 + np.cos(ang) * T2
    Z = 0.5 * (1.0 * U1 ** 2 + 9.0 * U2 ** 2)
    ax1.contour(T1, T2, Z, levels=[0.4, 1.2, 2.6, 4.5, 7.0], colors=C_BLUE, alpha=0.65, linewidths=1.2)

    # 真实梯度下降轨迹
    A = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]]) @ np.diag([1.0, 9.0]) @ np.array([[np.cos(ang), np.sin(ang)], [-np.sin(ang), np.cos(ang)]])
    pt = np.array([-2.1, 1.35])
    pts = [pt.copy()]
    lr = 0.185
    for _ in range(14):
        pt = pt - lr * (A @ pt)
        pts.append(pt.copy())
    pts = np.array(pts)
    ax1.plot(pts[:, 0], pts[:, 1], "-o", color=C_RED, markersize=3.8, lw=1.6, label="负梯度迭代轨迹")
    ax1.scatter([0], [0], color=C_GREEN, s=55, zorder=5, label=r"唯一碗底 $\theta^*$")
    ax1.set_xlim(-2.5, 2.5)
    ax1.set_ylim(-2.5, 2.5)
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

    # Panel 2: 半正定平坦山谷
    ax2 = fig.add_subplot(gs[0, 1])
    style_axis(ax2, r"半正定退化长槽 ($\lambda_1=4, \lambda_2=0$)", r"参数 $\theta_1$", r"参数 $\theta_2$")
    Z_psd = 0.5 * (4.0 * U2 ** 2)
    ax2.contourf(T1, T2, Z_psd, levels=12, cmap="Blues", alpha=0.55)
    ax2.contour(T1, T2, Z_psd, levels=[0.3, 1.2, 2.8, 5.0], colors=C_NAVY, linewidths=1.1, alpha=0.7)
    line_t = np.linspace(-2.3, 2.3, 50)
    ax2.plot(line_t * np.cos(ang), line_t * np.sin(ang), color=C_AMBER, lw=2.6, ls="--", label="零特征值谷底线（无穷多解）")
    ax2.set_xlim(-2.5, 2.5)
    ax2.set_ylim(-2.5, 2.5)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

    # Panel 3: 真实 float64 中心差分 vs 前向差分 U 型误差曲线
    ax3 = fig.add_subplot(gs[0, 2])
    style_axis(ax3, "float64 数值微分总误差 U 型曲线", r"扰动步长 $\epsilon$", "相对梯度误差")
    eps_arr = np.logspace(-15, -1, 60)
    x0 = 1.3
    f = lambda x: np.sin(x) + 0.5 * np.exp(x)
    df_true = np.cos(x0) + 0.5 * np.exp(x0)
    err_fwd = np.abs((f(x0 + eps_arr) - f(x0)) / eps_arr - df_true) / abs(df_true)
    err_ctr = np.abs((f(x0 + eps_arr) - f(x0 - eps_arr)) / (2.0 * eps_arr) - df_true) / abs(df_true)

    ax3.loglog(eps_arr, err_fwd, "--", color=C_AMBER, lw=1.7, label=r"前向差分 $O(\epsilon)$")
    ax3.loglog(eps_arr, err_ctr, "-", color=C_BLUE, lw=2.2, label=r"中心差分 $O(\epsilon^2)+O(\epsilon_{\mathrm{mach}}/\epsilon)$")
    best_idx = int(np.argmin(err_ctr))
    ax3.scatter([eps_arr[best_idx]], [err_ctr[best_idx]], color=C_GREEN, s=55, zorder=5)
    ax3.annotate("甜蜜点 $\\epsilon \\approx 10^{-6}$",
                 xy=(eps_arr[best_idx], err_ctr[best_idx]),
                 xytext=(1e-11, 2e-11),
                 fontsize=8.5, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=1.1))
    ax3.set_ylim(1e-13, 1e0)
    ax3.legend(loc="upper left", fontsize=7.9, frameon=True, facecolor="white")

    save_clean(fig, "ch01_quadratic_contours_and_gradcheck.png")


# ==================== 5. Day 01 NumPy 广播膨胀陷阱左右对称图 ====================
def make_ch01_broadcasting():
    fig = plt.figure(figsize=(11.8, 4.1))
    add_outer_card(fig)
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.91, "NumPy 广播机制（右对齐、左补 1、长度 1 拉伸）：隐形膨胀陷阱 vs 工程防呆规范",
            ha="center", va="center", fontsize=12.6, fontweight="bold", color=C_NAVY)

    # 左右严格对称两张大子卡：左中心 0.265 (宽 0.43)，右中心 0.735 (宽 0.43)
    left_panel = FancyBboxPatch((0.04, 0.08), 0.44, 0.74, boxstyle="round,pad=0.01,rounding_size=0.025",
                                facecolor=C_LIGHT_RED, edgecolor=C_RED, linewidth=1.4)
    right_panel = FancyBboxPatch((0.52, 0.08), 0.44, 0.74, boxstyle="round,pad=0.01,rounding_size=0.025",
                                 facecolor=C_LIGHT_GREEN, edgecolor=C_GREEN, linewidth=1.4)
    ax.add_patch(left_panel)
    ax.add_patch(right_panel)

    ax.text(0.26, 0.75, "错误示范：(100, 1) - (100,) 静默膨胀为方阵", ha="center", va="center", fontsize=11, fontweight="bold", color=C_RED)
    draw_box(ax, 0.148, 0.56, 0.165, 0.17, "X @ theta", "二维列向量\nShape: (100, 1)", fc="white", ec=C_BLUE, tc=C_NAVY, fs=9.8, sub_fs=8.4)
    ax.text(0.26, 0.56, "−", ha="center", va="center", fontsize=16, fontweight="bold", color=C_RED)
    draw_box(ax, 0.372, 0.56, 0.165, 0.17, "一维标签 y", "原 (100,)\n左补 1 → (1, 100)", fc="white", ec=C_AMBER, tc=C_DARK_AMBER, fs=9.8, sub_fs=8.4)
    draw_arrow(ax, 0.26, 0.46, 0.26, 0.36, color=C_RED, lw=1.8)
    draw_box(ax, 0.26, 0.23, 0.385, 0.20, "灾难结果：err 膨胀为 (100, 100) 方阵",
             r"程序不报语法错，但第 (i, j) 格算成了 $\hat{y}^{(i)} - y^{(j)}$" + "\n均值与梯度全部算错，且百倍吞噬内存",
             fc="white", ec=C_RED, tc=C_RED, fs=9.8, sub_fs=8.3)

    ax.text(0.74, 0.75, "标准规范：reshape(-1, 1) 锁死二维列向量", ha="center", va="center", fontsize=11, fontweight="bold", color=C_TEAL)
    draw_box(ax, 0.628, 0.56, 0.165, 0.17, "X @ theta", "二维列向量\nShape: (100, 1)", fc="white", ec=C_BLUE, tc=C_NAVY, fs=9.8, sub_fs=8.4)
    ax.text(0.74, 0.56, "−", ha="center", va="center", fontsize=16, fontweight="bold", color=C_TEAL)
    draw_box(ax, 0.852, 0.56, 0.165, 0.17, "y.reshape(-1,1)", "严格二维列向量\nShape: (100, 1)", fc="white", ec=C_GREEN, tc=C_TEAL, fs=9.8, sub_fs=8.4)
    draw_arrow(ax, 0.74, 0.46, 0.74, 0.36, color=C_GREEN, lw=1.8)
    draw_box(ax, 0.74, 0.23, 0.385, 0.20, "精准结果：err 保持为 (100, 1) 列向量",
             r"逐样本严格一一对应相减 $e^{(i)} = \hat{y}^{(i)} - y^{(i)}$" + "\n配合 keepdims=True 与 assert 形状护栏彻底杜绝隐患",
             fc="white", ec=C_GREEN, tc=C_TEAL, fs=9.8, sub_fs=8.3)

    save_clean(fig, "ch01_broadcasting_trap_diagram.png")


# ==================== 6. Day 02 标准化加速与列空间正交投影 ====================
def make_ch02_standardization_and_projection():
    fig = plt.figure(figsize=(12.2, 4.6))
    add_outer_card(fig)
    fig.suptitle("Day 02 线性回归核心几何：特征标准化消除锯齿震荡（左）与正规方程列空间正交投影（右）",
                 fontsize=12.6, fontweight="bold", color=C_NAVY, y=0.94)

    gs = fig.add_gridspec(1, 2, left=0.07, right=0.94, bottom=0.14, top=0.80, wspace=0.24)

    # 左图：标准化前后真实等高线轨迹对比（归一化到相对最优解偏移坐标）
    ax1 = fig.add_subplot(gs[0, 0])
    style_axis(ax1, "Z-score 标准化前后梯度下降轨迹对比", r"权重偏移 $\Delta \theta_1$", r"权重偏移 $\Delta \theta_2$")
    u = np.linspace(-2.2, 2.2, 150)
    v = np.linspace(-2.2, 2.2, 150)
    U, V = np.meshgrid(u, v)
    ax1.contour(U, V, 0.5 * (U ** 2 + 14.0 * V ** 2), levels=[0.5, 2.0, 5.0, 10.0], colors=C_RED, linestyles="--", alpha=0.38, linewidths=1.0)
    ax1.contour(U, V, 0.5 * (1.2 * U ** 2 + 1.0 * V ** 2), levels=[0.3, 1.0, 2.2, 3.8], colors=C_BLUE, alpha=0.55, linewidths=1.1)

    # 病态轨迹 vs 标准化轨迹
    p_bad = np.array([-1.95, 1.15])
    bad_hist = [p_bad.copy()]
    H_bad = np.array([[1.0, 0.0], [0.0, 14.0]])
    for _ in range(16):
        p_bad = p_bad - 0.128 * (H_bad @ p_bad)
        bad_hist.append(p_bad.copy())
    bad_hist = np.array(bad_hist)

    p_good = np.array([-1.95, 1.15])
    good_hist = [p_good.copy()]
    H_good = np.array([[1.2, 0.15], [0.15, 1.0]])
    for _ in range(10):
        p_good = p_good - 0.65 * (H_good @ p_good)
        good_hist.append(p_good.copy())
    good_hist = np.array(good_hist)

    ax1.plot(bad_hist[:, 0], bad_hist[:, 1], "--o", color=C_RED, markersize=3.5, lw=1.4, label=r"未标准化 ($\kappa \gg 1$，步长受限剧烈震荡)")
    ax1.plot(good_hist[:, 0], good_hist[:, 1], "-s", color=C_GREEN, markersize=4.0, lw=2.0, label=r"Z-score 标准化后 ($\kappa \approx 1$，笔直收敛)")
    ax1.scatter([0], [0], color=C_NAVY, s=65, zorder=6, label=r"最优解 $\Delta\theta = 0$")
    ax1.set_xlim(-2.2, 2.2)
    ax1.set_ylim(-2.2, 2.2)
    ax1.legend(loc="lower right", fontsize=8.3, frameon=True, facecolor="white")

    # 右图：2D 画布绘制清晰立体的列空间 C(X) 正交投影几何
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.set_facecolor(C_BG)
    for sp in ax2.spines.values():
        sp.set_color(C_BORDER)
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 7.2)
    ax2.set_title(r"正规方程几何本质：样本空间 $\mathbb{R}^n$ 列空间正交投影", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)

    # 绘制平行四边形平面 R(X)
    plane_xy = np.array([[0.8, 1.1], [6.9, 1.1], [9.2, 3.2], [3.1, 3.2]])
    poly = patches.Polygon(plane_xy, closed=True, facecolor="#DBEAFE", edgecolor=C_BLUE, lw=1.5, alpha=0.85)
    ax2.add_patch(poly)
    ax2.text(2.45, 1.45, r"列空间平面 $\mathcal{R}(X) = \{X\theta : \theta \in \mathbb{R}^{d+1}\}$", fontsize=9.3, fontweight="bold", color=C_NAVY)

    O = np.array([2.5, 2.0])
    Y_hat = np.array([6.3, 2.35])
    Y_obs = np.array([6.3, 5.85])
    Y_other = np.array([4.3, 2.75])

    ax2.scatter([O[0]], [O[1]], color=C_SLATE, s=30, zorder=5)
    ax2.text(O[0] - 0.35, O[1] - 0.3, r"$\mathbf{0}$", fontsize=10, fontweight="bold", color=C_SLATE)

    # 向量箭头
    draw_arrow(ax2, O[0], O[1], Y_obs[0], Y_obs[1], color=C_AMBER, lw=2.3)
    ax2.text(1.35, 4.45, r"观测标签向量 $\vec{y} \in \mathbb{R}^n$", fontsize=9.6, fontweight="bold", color=C_DARK_AMBER)

    draw_arrow(ax2, O[0], O[1], Y_hat[0], Y_hat[1], color=C_GREEN, lw=2.3)
    ax2.text(4.8, 1.75, r"最优垂足 $\hat{y}^* = X\theta^* = H\vec{y}$", fontsize=9.4, fontweight="bold", color=C_TEAL)

    draw_arrow(ax2, Y_hat[0], Y_hat[1], Y_obs[0], Y_obs[1], color=C_RED, lw=2.2)
    ax2.text(6.55, 4.2, "最优残差 $e = \\vec{y} - X\\theta^*$\n$e \\perp \\mathcal{R}(X) \\Leftrightarrow X^\\top e = \\mathbf{0}$",
             fontsize=9.2, fontweight="bold", color=C_RED,
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_RED, lw=0.9))

    # 直角标记
    ax2.plot([6.02, 6.02, 6.30], [2.32, 2.62, 2.65], color=C_RED, lw=1.4)

    # 任意非最优斜边对比
    ax2.plot([O[0], Y_other[0]], [O[1], Y_other[1]], color=C_MUTED, lw=1.2, ls=":")
    ax2.plot([Y_other[0], Y_obs[0]], [Y_other[1], Y_obs[1]], color=C_MUTED, lw=1.4, ls="--")
    ax2.scatter([Y_other[0]], [Y_other[1]], color=C_MUTED, s=25)
    ax2.text(3.05, 2.9, r"任意猜测 $X\theta$", fontsize=8.6, color=C_SLATE)
    ax2.text(4.65, 4.95, "斜边更长", fontsize=8.5, color=C_MUTED, rotation=48)

    save_clean(fig, "ch02_gd_standardization_and_projection.png")


# ==================== 7. Day 02 噪声分布 MLE 与 LWR 带宽对比 ====================
def make_ch02_mle_and_lwr():
    fig = plt.figure(figsize=(12.2, 4.5))
    add_outer_card(fig)
    fig.suptitle("Day 02 概率视角与非参数拓展：高斯/拉普拉斯噪声鲁棒对比（左）与 LWR 局部加权带宽控制（右）",
                 fontsize=12.5, fontweight="bold", color=C_NAVY, y=0.94)

    gs = fig.add_gridspec(1, 2, left=0.07, right=0.95, bottom=0.15, top=0.80, wspace=0.23)

    # 左图：带离群点的回归 MSE vs MAE
    ax1 = fig.add_subplot(gs[0, 0])
    style_axis(ax1, "厚尾异常点下：高斯 MLE (MSE) vs 拉普拉斯 MLE (MAE)", "输入特征 x", "连续目标 y")
    rng = np.random.default_rng(12)
    x = np.linspace(0.5, 5.5, 18)
    y = 1.2 + 0.9 * x + rng.normal(0, 0.22, size=len(x))
    x_all = np.append(x, [5.0, 5.3])
    y_all = np.append(y, [11.5, 12.2])  # 两个厚尾异常点

    # OLS (MSE)
    X_aug = np.column_stack([np.ones_like(x_all), x_all])
    th_mse = np.linalg.solve(X_aug.T @ X_aug, X_aug.T @ y_all)

    # IRLS 近似求解 L1 (MAE)
    th_mae = th_mse.copy()
    for _ in range(40):
        r = np.maximum(np.abs(y_all - X_aug @ th_mae), 1e-4)
        w = 1.0 / r
        th_mae = np.linalg.solve(X_aug.T @ (X_aug * w[:, None]), X_aug.T @ (y_all * w))

    xx = np.linspace(0.3, 5.7, 100)
    ax1.scatter(x, y, color=C_BLUE, s=36, alpha=0.85, label="正常观测样本")
    ax1.scatter([5.0, 5.3], [11.5, 12.2], color=C_RED, marker="^", s=70, zorder=5, label="厚尾离群异常样本")
    ax1.plot(xx, th_mse[0] + th_mse[1] * xx, "--", color=C_AMBER, lw=2.2, label="高斯噪声 MLE → MSE（被异常点拉偏）")
    ax1.plot(xx, th_mae[0] + th_mae[1] * xx, "-", color=C_GREEN, lw=2.4, label="拉普拉斯 MLE → MAE（稳健贴合主干）")
    ax1.legend(loc="upper left", fontsize=8.3, frameon=True, facecolor="white")

    # 右图：LWR 不同带宽 tau 拟合正弦非线性数据
    ax2 = fig.add_subplot(gs[0, 1])
    style_axis(ax2, r"局部加权线性回归 (LWR) 带宽 $\tau$ 的偏差-方差权衡", "输入特征 x", "预测值 y")
    xs = np.linspace(0.0, 6.2, 48)
    ys = np.sin(xs) + rng.normal(0, 0.14, size=len(xs))
    Xs_aug = np.column_stack([np.ones_like(xs), xs])
    grid = np.linspace(0.0, 6.2, 180)

    def lwr_curve(tau):
        out = []
        for xq in grid:
            w = np.exp(-((xs - xq) ** 2) / (2.0 * tau ** 2))
            A = Xs_aug.T @ (Xs_aug * w[:, None]) + 1e-8 * np.eye(2)
            b = Xs_aug.T @ (ys * w)
            th = np.linalg.solve(A, b)
            out.append(th[0] + th[1] * xq)
        return np.array(out)

    ax2.scatter(xs, ys, color=C_SLATE, s=24, alpha=0.65, label="带噪非线性训练点")
    ax2.plot(grid, lwr_curve(0.09), ":", color=C_RED, lw=1.7, label=r"$\tau = 0.09$（过窄：高频抖动过拟合）")
    ax2.plot(grid, lwr_curve(0.42), "-", color=C_BLUE, lw=2.5, label=r"$\tau = 0.42$（适中：平滑追踪真实曲率）")
    ax2.plot(grid, lwr_curve(4.0), "--", color=C_AMBER, lw=1.9, label=r"$\tau = 4.00$（过宽：退化为全局直线欠拟合）")
    ax2.set_ylim(-1.55, 1.55)
    ax2.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="white")

    save_clean(fig, "ch02_noise_mle_and_lwr_bandwidth.png")


# ==================== 8. Day 03 从线性打分到三大分类分支对称架构图 ====================
def make_ch03_framework():
    fig = plt.figure(figsize=(12.2, 5.2))
    add_outer_card(fig)
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.93, "Day 03 从回归到二分类：线性打分的三条演化分支与优化求解全景图",
            ha="center", va="center", fontsize=13, fontweight="bold", color=C_NAVY)

    # 顶部居中公共起点
    draw_box(ax, 0.50, 0.78, 0.38, 0.13,
             "公共线性打分（Logit / 超平面有向距离）",
             r"$z = \theta^\top x = \theta_0 + \theta_1 x_1 + \dots + \theta_d x_d \in (-\infty, +\infty)$",
             fc=C_LIGHT_BLUE, ec=C_NAVY, tc=C_NAVY, fs=10.5, sub_fs=9.0, lw=1.7)

    # 三条分支严格三等分对称：cx = 0.18, 0.50, 0.82，等宽 0.276
    draw_arrow(ax, 0.38, 0.71, 0.18, 0.625, color=C_AMBER, lw=1.7)
    draw_arrow(ax, 0.50, 0.71, 0.50, 0.625, color=C_BLUE, lw=2.0)
    draw_arrow(ax, 0.62, 0.71, 0.82, 0.625, color=C_SLATE, lw=1.7)

    draw_box(
        ax, 0.18, 0.455, 0.276, 0.32,
        "分支 A：恒等映射（直接用 OLS）",
        r"激活: $h(x) = z \in (-\infty, +\infty)$" + "\n"
        r"损失: 平方误差 $\frac{1}{2}(z - y)^2$" + "\n"
        "痛点 1: 输出越出 [0,1] 无概率语义\n痛点 2: 远端正确正例强行压平直线\n导致阈值 0.5 严重偏移误判",
        fc=C_LIGHT_AMBER, ec=C_AMBER, tc=C_DARK_AMBER, fs=10.0, sub_fs=8.4
    )
    draw_box(
        ax, 0.50, 0.455, 0.276, 0.32,
        "分支 B：Sigmoid 映射（逻辑回归）",
        r"激活: $g(z) = 1 / (1 + e^{-z}) \in (0, 1)$" + "\n"
        r"本质: 对数几率 $\ln\frac{p}{1-p} = \theta^\top x$" + "\n"
        "建模: 伯努利极大似然 → 二元交叉熵 BCE\n"
        r"梯度抵消: $\partial L / \partial z = p - y$（无死锁）" + "\n"
        r"决策面: $\theta^\top x = 0$（稳健线性边界）",
        fc=C_LIGHT_GREEN, ec=C_GREEN, tc=C_TEAL, fs=10.1, sub_fs=8.35, lw=1.9
    )
    draw_box(
        ax, 0.82, 0.455, 0.276, 0.32,
        "分支 C：硬阶跃映射（感知机）",
        r"激活: $g(z) = \mathbb{I}[z \geq 0] \in \{0, 1\}$" + "\n"
        r"更新: $\theta \leftarrow \theta + \alpha (y - \hat{y}) x$" + "\n"
        "特点: 仅错分样本推动超平面法向量旋转\n局限 1: 无概率输出、非极大似然导出\n局限 2: 线性不可分时永不收敛持续震荡",
        fc=C_BG, ec=C_SLATE, tc=C_SLATE, fs=10.0, sub_fs=8.4
    )

    # 底部居中：逻辑回归全局凸性与双优化引擎对比
    draw_arrow(ax, 0.50, 0.288, 0.50, 0.215, color=C_GREEN, lw=1.9)
    draw_box(
        ax, 0.50, 0.12, 0.876, 0.155,
        r"逻辑回归全局凸性定理：海森矩阵 $H = \frac{1}{n} X^\top D X \succeq 0$（绝无局部最优陷阱）",
        r"一阶 BGD / Mini-batch SGD：每步 $O(nd)$ 适配百万维高维稀疏场景   |   二阶牛顿法（Fisher Scoring）：局部二次碗逼近 6 步达 $10^{-16}$，单步 $O(nd^2 + d^3)$ 统治低维建模",
        fc=C_LIGHT_VIOLET, ec=C_VIOLET, tc="#5B21B6", fs=10.0, sub_fs=8.4
    )

    save_clean(fig, "ch03_classification_branch_framework.png")


# ==================== 9. Day 03 离群点破坏力与 BCE vs MSE 梯度死锁 ====================
def make_ch03_outlier_and_loss():
    fig = plt.figure(figsize=(12.2, 4.6))
    add_outer_card(fig)
    fig.suptitle("Day 03 逻辑回归两大核心直觉：抗极端离群点边界（左）与交叉熵消除 MSE 饱和梯度死锁（右）",
                 fontsize=12.5, fontweight="bold", color=C_NAVY, y=0.94)

    gs = fig.add_gridspec(1, 2, left=0.07, right=0.95, bottom=0.15, top=0.80, wspace=0.23)

    # 左图：1D 离群点实验（取 x_outlier = 18 便于清晰看清整段视觉比例）
    ax1 = fig.add_subplot(gs[0, 0])
    style_axis(ax1, "远端恶性样本 (x = 18) 拽垮 OLS vs 逻辑回归稳健", "肿瘤直径特征 x", "预测值 / 正类概率 p")
    xs = np.array([1.0, 1.5, 2.0, 2.5, 3.5, 4.0, 4.5, 5.0, 18.0])
    ys = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    Xa = np.column_stack([np.ones_like(xs), xs])
    th_ols = np.linalg.solve(Xa.T @ Xa, Xa.T @ ys)
    thr_ols = (0.5 - th_ols[0]) / th_ols[1]

    # Newton 求解 1D LR
    th_lr = np.zeros(2)
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-(Xa @ th_lr)))
        g = (Xa.T @ (p - ys)) / len(ys) + np.array([0.0, 1e-4 * th_lr[1]])
        w = p * (1.0 - p)
        H = (Xa.T @ (Xa * w[:, None])) / len(ys) + np.diag([1e-9, 1e-4])
        th_lr -= np.linalg.solve(H, g)
    thr_lr = -th_lr[0] / th_lr[1]

    grid = np.linspace(0.0, 19.0, 300)
    ax1.axhline(0.5, color=C_MUTED, ls=":", lw=1.1)
    ax1.plot(grid, th_ols[0] + th_ols[1] * grid, "--", color=C_AMBER, lw=2.2, label=f"最小二乘 OLS（阈值漂移至 x={thr_ols:.2f}，漏诊）")
    ax1.plot(grid, 1.0 / (1.0 + np.exp(-(th_lr[0] + th_lr[1] * grid))), "-", color=C_BLUE, lw=2.6, label=f"逻辑回归 Sigmoid（阈值稳守 x={thr_lr:.2f}，全对）")
    ax1.scatter(xs[:4], ys[:4], color=C_BLUE, s=48, zorder=5, label="良性样本 (y = 0)")
    ax1.scatter(xs[4:8], ys[4:8], color=C_GREEN, s=48, zorder=5, label="常规恶性样本 (y = 1)")
    ax1.scatter([xs[8]], [ys[8]], color=C_RED, marker="D", s=68, zorder=6, label="远端明显恶性样本 (x = 18)")
    ax1.axvline(thr_lr, color=C_BLUE, ls="--", lw=1.1, alpha=0.6)
    ax1.axvline(thr_ols, color=C_AMBER, ls="--", lw=1.1, alpha=0.7)
    ax1.set_ylim(-0.15, 1.28)
    ax1.legend(loc="center right", fontsize=8.0, frameon=True, facecolor="white")

    # 右图：真实 y = 1 时 BCE vs MSE 的损失与梯度对比
    ax2 = fig.add_subplot(gs[0, 1])
    style_axis(ax2, "真实标签 y = 1 时：BCE 与 MSE 的梯度模长对比", r"线性打分 Logit $z = \theta^\top x$", r"关于 z 的梯度模长 $|\partial L / \partial z|$")
    z = np.linspace(-7.5, 5.5, 300)
    p = 1.0 / (1.0 + np.exp(-z))
    grad_bce = np.abs(p - 1.0)
    grad_mse = np.abs(p - 1.0) * p * (1.0 - p)

    ax2.fill_between(z, 0, 1.08, where=(z <= -2.5), color="#FEE2E2", alpha=0.55, label="极度自信但完全预测错误区 (z < -2.5)")
    ax2.plot(z, grad_bce, "-", color=C_BLUE, lw=2.6, label=r"交叉熵 BCE 梯度 $|p - y|$（错得越狠，推力越满）")
    ax2.plot(z, grad_mse, "--", color=C_RED, lw=2.3, label=r"平方损失 MSE 梯度 $|p - y|p(1-p)$（饱和坍缩死锁）")

    z_demo = -5.0
    p_demo = 1.0 / (1.0 + np.exp(-z_demo))
    ax2.scatter([z_demo, z_demo], [abs(p_demo - 1), abs(p_demo - 1) * p_demo * (1 - p_demo)], color=[C_BLUE, C_RED], s=50, zorder=6)
    ax2.annotate("z = -5 时:\nBCE 梯度 = 0.993\nMSE 梯度 = 0.0066 (衰减 150 倍)",
                 xy=(-5.0, 0.01), xytext=(-7.1, 0.42),
                 fontsize=8.4, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_RED, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax2.set_ylim(-0.04, 1.12)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    save_clean(fig, "ch03_outlier_and_bce_vs_mse.png")


# ==================== 10. Day 03 牛顿法二次收敛 vs 线性可分权重爆炸 ====================
def make_ch03_newton_and_explosion():
    fig = plt.figure(figsize=(12.2, 4.6))
    add_outer_card(fig)
    fig.suptitle("Day 03 二阶优化与正则化：牛顿法 6 步二次收敛奇迹（左）与线性可分无正则权重爆炸（右）",
                 fontsize=12.5, fontweight="bold", color=C_NAVY, y=0.94)

    gs = fig.add_gridspec(1, 2, left=0.07, right=0.95, bottom=0.15, top=0.80, wspace=0.23)

    # 左图：实测 Newton vs BGD 梯度范数对数收敛曲线
    ax1 = fig.add_subplot(gs[0, 0])
    style_axis(ax1, "实测梯度范数收敛对比：二阶牛顿法 vs 一阶 BGD", "迭代步数 Iteration k", r"梯度范数 $\|\nabla_\theta J(\theta)\|_2$（对数坐标）")
    rng = np.random.default_rng(42)
    X_raw = rng.normal(0.0, 1.5, size=(300, 2))
    X_raw[:, 1] *= 20.0
    logits = -0.5 + 1.8 * X_raw[:, 0:1] - 0.12 * X_raw[:, 1:2]
    y_bin = (rng.uniform(0, 1, size=(300, 1)) < (1.0 / (1.0 + np.exp(-logits)))).astype(float)
    X_std = (X_raw - X_raw.mean(0, keepdims=True)) / (X_raw.std(0, keepdims=True) + 1e-8)
    X_aug = np.hstack([np.ones((300, 1)), X_std])
    I_reg = np.diag([0.0, 1.0, 1.0])
    reg = 1e-2

    # Newton
    th = np.zeros((3, 1))
    nt_gn = []
    for _ in range(10):
        p = 1.0 / (1.0 + np.exp(-(X_aug @ th)))
        g = (X_aug.T @ (p - y_bin)) / 300.0 + reg * (I_reg @ th)
        nt_gn.append(max(float(np.linalg.norm(g)), 1e-17))
        if nt_gn[-1] < 1e-15:
            break
        w = p * (1.0 - p)
        H = (X_aug.T @ (X_aug * w)) / 300.0 + reg * I_reg
        th -= np.linalg.solve(H, g)

    # BGD
    th_g = np.zeros((3, 1))
    gd_gn = []
    for _ in range(200):
        p = 1.0 / (1.0 + np.exp(-(X_aug @ th_g)))
        g = (X_aug.T @ (p - y_bin)) / 300.0 + reg * (I_reg @ th_g)
        gd_gn.append(float(np.linalg.norm(g)))
        th_g -= 0.5 * g

    ax1.semilogy(range(len(nt_gn)), nt_gn, "-o", color=C_VIOLET, lw=2.5, markersize=5.5, label="二阶牛顿法（6 步直达 1.17e-16 机器极限）")
    ax1.semilogy(range(len(gd_gn)), gd_gn, "-", color=C_AMBER, lw=2.0, label="一阶 BGD (lr=0.5，200 步仅降至 2e-4)")
    ax1.annotate("二次收敛：有效零位数每步翻倍\n1e-3 → 1e-5 → 1e-9 → 1e-16",
                 xy=(6, nt_gn[-1]), xytext=(38, 1e-13),
                 fontsize=8.5, fontweight="bold", color=C_VIOLET,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_VIOLET, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_VIOLET, lw=1.2))
    ax1.set_xlim(-3, 200)
    ax1.set_ylim(1e-17, 1e0)
    ax1.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white")

    # 右图：完全线性可分数据上无正则逻辑回归 ||theta||_2 发散 vs L2 正则稳定
    ax2 = fig.add_subplot(gs[0, 1])
    style_axis(ax2, "完全线性可分数据：无正则 MLE 权重爆炸 vs L2 正则收敛", "梯度下降迭代步数 Epochs", r"参数向量模长 $\|\theta\|_2$")
    X_sep = np.vstack([rng.normal([0.8, 3.0], 0.4, (40, 2)), rng.normal([3.2, 1.0], 0.4, (40, 2))])
    y_sep = np.vstack([np.zeros((40, 1)), np.ones((40, 1))])
    Xa_sep = np.hstack([np.ones((80, 1)), X_sep])

    th_u = np.zeros((3, 1))
    th_r = np.zeros((3, 1))
    norm_u, norm_r = [], []
    steps = np.arange(1, 1501)
    for _ in steps:
        pu = 1.0 / (1.0 + np.exp(-(Xa_sep @ th_u)))
        th_u -= 0.5 * ((Xa_sep.T @ (pu - y_sep)) / 80.0)
        norm_u.append(float(np.linalg.norm(th_u)))

        pr = 1.0 / (1.0 + np.exp(-(Xa_sep @ th_r)))
        gr = (Xa_sep.T @ (pr - y_sep)) / 80.0 + 0.05 * (I_reg @ th_r)
        th_r -= 0.5 * gr
        norm_r.append(float(np.linalg.norm(th_r)))

    ax2.plot(steps, norm_u, "-", color=C_RED, lw=2.4, label=r"无正则 MLE ($\lambda=0$：为推概率至 0/1 持续发散)")
    ax2.plot(steps, norm_r, "--", color=C_GREEN, lw=2.4, label=r"加 L2 正则 ($\lambda=0.05$：迅速锁定唯一有限最优解)")
    ax2.annotate(r"斜率永不封顶，趋向 $+\infty$" + "\n导致测试集极端过拟合与溢出",
                 xy=(1350, norm_u[1349]), xytext=(520, 3.7),
                 fontsize=8.4, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C_RED, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax2.legend(loc="upper left", fontsize=8.1, frameon=True, facecolor="white")

    save_clean(fig, "ch03_newton_vs_gd_and_separable_explosion.png")


def make_ch04_glm_framework():
    """生成 Day 04 广义线性模型（GLM）指数族概率大一统严格对称架构图。"""
    fig = plt.figure(figsize=(12.2, 5.4))
    add_outer_card(fig, pad=0.010)
    ax = fig.add_axes([0.02, 0.03, 0.96, 0.94])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.955, "广义线性模型（GLM）指数族概率大一统架构：为什么四大模型梯度同源且全局凸",
            ha="center", va="center", fontsize=12.5, fontweight="bold", color=C_NAVY)

    # 顶层统一公理核心框（严格水平居中 cx = 0.50）
    draw_box(
        ax, 0.50, 0.815, 0.84, 0.165,
        "GLM 三大构造公设与指数族分布统一母式",
        r"$p(y;\eta)=b(y)\exp(\eta^\top T(y)-a(\eta)),\quad \eta=\theta^\top x,\quad h_\theta(x)=\mathbb{E}[T(y)\mid x]=\nabla_\eta a(\eta),\quad \mathrm{Var}[T(y)]=\nabla_\eta^2 a(\eta)\succeq 0$",
        fc=C_LIGHT_VIOLET, ec=C_VIOLET, tc="#5B21B6", fs=10.6, sub_fs=9.1, lw=1.6
    )

    # 中间四列严格左右对称分支：cxs = [0.135, 0.378, 0.622, 0.865]
    cxs = [0.135, 0.378, 0.622, 0.865]
    cols = [
        (
            "连续实值 · 高斯分布",
            r"$y\mid x \sim \mathcal{N}(\mu, 1)$" + "\n" + r"$\eta = \mu,\; a(\eta)=\frac{1}{2}\eta^2$",
            "普通最小二乘线性回归",
            r"$h_\theta(x)=a'(\eta)=\theta^\top x$" + "\n" + "恒等响应 · 导出均方误差 MSE",
            C_LIGHT_BLUE, C_BLUE, C_NAVY,
        ),
        (
            "二元分类 · 伯努利分布",
            r"$y\mid x \sim \mathrm{Bernoulli}(\phi)$" + "\n" + r"$\eta = \ln\frac{\phi}{1-\phi},\; a(\eta)=\ln(1+e^\eta)$",
            "二分类逻辑回归",
            r"$h_\theta(x)=a'(\eta)=\frac{1}{1+e^{-\theta^\top x}}$" + "\n" + "自然涌现 Sigmoid · 二元交叉熵",
            C_LIGHT_GREEN, C_GREEN, C_TEAL,
        ),
        (
            "多类互斥 · 类别分布",
            r"$y\mid x \sim \mathrm{Categorical}(\phi_1,\dots,\phi_k)$" + "\n" + r"$\eta_i=\ln(\phi_i/\phi_k),\; a(\eta)=\ln(1+\sum e^{\eta_j})$",
            "多分类 Softmax 回归",
            r"$\phi_i = \exp(\theta_i^\top x)\;/\;\sum_j \exp(\theta_j^\top x)$" + "\n" + "LLM 词表输出头 · 多类交叉熵",
            C_LIGHT_AMBER, C_AMBER, C_DARK_AMBER,
        ),
        (
            "非负计数 · 泊松分布",
            r"$y\mid x \sim \mathrm{Poisson}(\lambda)$" + "\n" + r"$\eta = \ln\lambda,\; a(\eta)=e^\eta$",
            "泊松计数回归",
            r"$h_\theta(x)=a'(\eta)=e^{\theta^\top x} > 0$" + "\n" + "门店客流 / 曝光点击频次建模",
            C_LIGHT_RED, C_RED, "#991B1B",
        ),
    ]

    for cx, (t1, s1, t2, s2, fc, ec, tc) in zip(cxs, cols):
        draw_arrow(ax, 0.50 if abs(cx - 0.50) < 0.01 else (0.35 if cx < 0.5 else 0.65), 0.728, cx, 0.648, color=ec, lw=1.5)
        draw_box(ax, cx, 0.555, 0.215, 0.165, t1, s1, fc=fc, ec=ec, tc=tc, fs=9.6, sub_fs=8.3, lw=1.45)
        draw_arrow(ax, cx, 0.468, cx, 0.402, color=ec, lw=1.5)
        draw_box(ax, cx, 0.310, 0.215, 0.165, t2, s2, fc=fc, ec=ec, tc=tc, fs=9.6, sub_fs=8.3, lw=1.45)
        draw_arrow(ax, cx, 0.223, cx, 0.165, color=C_NAVY, lw=1.4)

    # 底层统一优化定理横栏（严格水平居中 cx = 0.50）
    draw_box(
        ax, 0.50, 0.095, 0.88, 0.125,
        "指数族统一优化推论（彻底解开原书第 24 页留下的梯度同形悬念）",
        r"负对数似然梯度恒为 $\nabla_\theta J = \frac{1}{n}X^\top(h_\theta(X) - y)$，海森矩阵恒为 $H = \frac{1}{n}X^\top \mathrm{diag}(\mathrm{Var}[y^{(i)}]) X \succeq 0$（全族天然全局凸）",
        fc="#F1F5F9", ec=C_NAVY, tc=C_NAVY, fs=10.0, sub_fs=8.8, lw=1.5
    )

    save_clean(fig, "ch04_glm_unification_framework.png")


def make_ch04_softmax_and_temperature():
    """生成 Day 04 三分类 Softmax 线性决策边界（左）与大模型解码温度缩放效应（右）对称双联图。"""
    fig = plt.figure(figsize=(12.2, 4.65))
    add_outer_card(fig, pad=0.010)
    gs = fig.add_gridspec(1, 2, left=0.065, right=0.955, bottom=0.14, top=0.86, wspace=0.22)

    # 左图：实测训练三分类 Softmax 回归的分片线性决策域
    ax1 = fig.add_subplot(gs[0, 0])
    style_axis(ax1, "三分类 Softmax 回归实测：分片线性超平面决策域", r"特征维度 $x_1$", r"特征维度 $x_2$")

    rng = np.random.default_rng(2026)
    X0 = rng.normal(loc=[-1.6, -1.0], scale=0.60, size=(65, 2))
    X1 = rng.normal(loc=[1.6, -1.0], scale=0.60, size=(65, 2))
    X2 = rng.normal(loc=[0.0, 1.65], scale=0.60, size=(65, 2))
    X_all = np.vstack([X0, X1, X2])
    Xa = np.hstack([np.ones((len(X_all), 1)), X_all])
    y_idx = np.array([0] * 65 + [1] * 65 + [2] * 65)
    Y_oh = np.eye(3)[y_idx]

    Theta = np.zeros((3, 3))
    I_reg = np.diag([0.0, 1.0, 1.0])
    for _ in range(350):
        Z = Xa @ Theta
        Z_shift = Z - Z.max(axis=1, keepdims=True)
        P = np.exp(Z_shift) / np.sum(np.exp(Z_shift), axis=1, keepdims=True)
        grad = (Xa.T @ (P - Y_oh)) / len(Xa) + 1e-2 * (I_reg @ Theta)
        Theta -= 0.5 * grad

    gx = np.linspace(-3.4, 3.4, 240)
    gy = np.linspace(-2.8, 3.4, 240)
    GX, GY = np.meshgrid(gx, gy)
    G_aug = np.column_stack([np.ones(GX.ravel().shape), GX.ravel(), GY.ravel()])
    GZ = G_aug @ Theta
    GZ -= GZ.max(axis=1, keepdims=True)
    GP = np.exp(GZ) / np.sum(np.exp(GZ), axis=1, keepdims=True)
    G_cls = np.argmax(GP, axis=1).reshape(GX.shape)

    from matplotlib.colors import ListedColormap
    cmap_bg = ListedColormap(["#DBEAFE", "#D1FAE5", "#FEF3C7"])
    ax1.contourf(GX, GY, G_cls, levels=[-0.5, 0.5, 1.5, 2.5], cmap=cmap_bg, alpha=0.72)
    ax1.contour(GX, GY, G_cls, levels=[0.5, 1.5], colors=C_NAVY, linewidths=1.6, linestyles="--")

    ax1.scatter(X0[:, 0], X0[:, 1], c=C_BLUE, s=26, edgecolors="white", lw=0.5, label="类别 1 样本")
    ax1.scatter(X1[:, 0], X1[:, 1], c=C_GREEN, s=26, marker="s", edgecolors="white", lw=0.5, label="类别 2 样本")
    ax1.scatter(X2[:, 0], X2[:, 1], c=C_AMBER, s=30, marker="^", edgecolors="white", lw=0.5, label="类别 3 样本")
    ax1.text(0.0, -0.08, r"三线交汇点" + "\n" + r"$\theta_1^\top x = \theta_2^\top x = \theta_3^\top x$",
             ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_NAVY,
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=C_NAVY, lw=0.9))
    ax1.set_xlim(-3.4, 3.4)
    ax1.set_ylim(-2.8, 3.4)
    ax1.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")

    # 右图：温度系数 tau 对 Softmax 概率分布熵的塑造（衔接 LLM 采样解码）
    ax2 = fig.add_subplot(gs[0, 1])
    style_axis(ax2, r"Softmax 温度缩放 $\mathrm{softmax}(t / \tau)$（衔接大模型采样）",
               "候选类别 / 词表 Token（固定原始打分 t = [2.2, 1.0, -0.4, -1.3]）", "归一化输出概率")

    raw_t = np.array([2.2, 1.0, -0.4, -1.3])
    labels_tok = ["Token A\n(t=2.2)", "Token B\n(t=1.0)", "Token C\n(t=-0.4)", "Token D\n(t=-1.3)"]
    x_pos = np.arange(len(raw_t))
    width = 0.25

    configs = [
        (0.30, C_VIOLET, r"低温 $\tau=0.3$（尖锐趋近贪心 One-hot）"),
        (1.00, C_BLUE, r"标准 $\tau=1.0$（原始极大似然概率）"),
        (3.50, C_AMBER, r"高温 $\tau=3.5$（平坦高熵鼓励多样探索）"),
    ]
    for idx, (tau, col, lab) in enumerate(configs):
        st = raw_t / tau
        st -= np.max(st)
        p_tau = np.exp(st) / np.sum(np.exp(st))
        bars = ax2.bar(x_pos + (idx - 1) * width, p_tau, width=width * 0.92, color=col, alpha=0.88, edgecolor="white", label=lab)
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, color=C_SLATE)

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels_tok, fontsize=8.8)
    ax2.set_ylim(0, 1.08)
    ax2.legend(loc="upper right", fontsize=8.2, frameon=True, facecolor="white")

    save_clean(fig, "ch04_softmax_boundaries_and_temperature.png")


def make_ch04_roc_pr_imbalance():
    """生成 Day 04 样本平衡 (1:1) vs 极度不平衡 (1:50) 下 ROC 曲线稳定性与 PR 曲线敏感性实测对比图。"""
    fig = plt.figure(figsize=(12.2, 4.65))
    add_outer_card(fig, pad=0.010)
    gs = fig.add_gridspec(1, 2, left=0.065, right=0.955, bottom=0.14, top=0.86, wspace=0.22)

    rng = np.random.default_rng(7)
    pos_scores = rng.normal(loc=1.55, scale=1.0, size=600)
    neg_bal = rng.normal(loc=0.0, scale=1.0, size=600)          # 1 : 1 平衡负样本
    neg_imb = rng.normal(loc=0.0, scale=1.0, size=30000)        # 1 : 50 极度不平衡负样本

    def get_roc_pr(pos_s, neg_s):
        y = np.concatenate([np.ones(len(pos_s)), np.zeros(len(neg_s))])
        s = np.concatenate([pos_s, neg_s])
        order = np.argsort(-s)
        y_sorted = y[order]
        tps = np.cumsum(y_sorted == 1)
        fps = np.cumsum(y_sorted == 0)
        tpr = np.concatenate([[0.0], tps / len(pos_s)])
        fpr = np.concatenate([[0.0], fps / len(neg_s)])
        prec = tps / (tps + fps)
        rec = tps / len(pos_s)
        # prepend (recall=0, precision=1)
        prec = np.concatenate([[1.0], prec])
        rec = np.concatenate([[0.0], rec])
        roc_auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
        pr_auc = float(np.trapezoid(prec, rec) if hasattr(np, "trapezoid") else np.trapz(prec, rec))
        return fpr, tpr, roc_auc, rec, prec, pr_auc

    fpr_b, tpr_b, rauc_b, rec_b, prec_b, pauc_b = get_roc_pr(pos_scores, neg_bal)
    fpr_i, tpr_i, rauc_i, rec_i, prec_i, pauc_i = get_roc_pr(pos_scores, neg_imb)

    # 左图：ROC 曲线（负样本暴增 50 倍，曲线几乎完全重合）
    ax1 = fig.add_subplot(gs[0, 0])
    style_axis(ax1, "ROC 曲线：对正负比例缩放天然不敏感", "假正例率 FPR = FP / (FP + TN)", "真正例率 TPR (Recall) = TP / (TP + FN)")
    ax1.plot(fpr_b, tpr_b, "-", color=C_BLUE, lw=2.5, label=f"1:1 平衡数据集 (ROC-AUC = {rauc_b:.3f})")
    ax1.plot(fpr_i, tpr_i, "--", color=C_RED, lw=2.2, label=f"1:50 极度不平衡 (ROC-AUC = {rauc_i:.3f})")
    ax1.plot([0, 1], [0, 1], ":", color=C_MUTED, lw=1.4, label="随机猜测基线 (AUC = 0.500)")
    ax1.fill_between(fpr_i, 0, tpr_i, color=C_BLUE, alpha=0.08)
    ax1.annotate("两条 ROC 几乎完全重合\n因 TPR 与 FPR 各自在\n正/负类内部独立归一化",
                 xy=(0.16, 0.78), xytext=(0.36, 0.36),
                 fontsize=8.6, fontweight="bold", color=C_NAVY,
                 bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_NAVY, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_NAVY, lw=1.2))
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.04)
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white")

    # 右图：PR 曲线（同一组打分分布，负样本暴增 50 倍后查准率骤降）
    ax2 = fig.add_subplot(gs[0, 1])
    style_axis(ax2, "PR 曲线：精准暴露极度不平衡下的假阳性洪峰", "查全率 Recall = TP / (TP + FN)", "查准率 Precision = TP / (TP + FP)")
    ax2.plot(rec_b, prec_b, "-", color=C_BLUE, lw=2.5, label=f"1:1 平衡数据集 (PR-AUC = {pauc_b:.3f})")
    ax2.plot(rec_i, prec_i, "-", color=C_RED, lw=2.5, label=f"1:50 极度不平衡 (PR-AUC = {pauc_i:.3f})")
    ax2.axhline(600 / 30600, linestyle=":", color=C_RED, lw=1.4, label="1:50 随机猜测基线 (正例率 = 0.020)")
    ax2.fill_between(rec_i, 0, prec_i, color=C_RED, alpha=0.09)
    ax2.annotate("负样本扩容 50 倍后：\n微小 FPR 也会产生海量 FP\n迅速冲垮分母 TP + FP",
                 xy=(0.24, 0.24), xytext=(0.36, 0.44),
                 fontsize=8.6, fontweight="bold", color=C_RED,
                 bbox=dict(boxstyle="round,pad=0.28", fc="white", ec=C_RED, lw=0.9),
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2))
    ax2.set_xlim(-0.02, 1.02)
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(loc="upper right", fontsize=8.1, frameon=True, facecolor="white")

    save_clean(fig, "ch04_roc_pr_imbalance_and_auc_ranksum.png")


def make_causal_strip(filename, chapter_tag, steps_list):
    """生成严格水平居中对称的四步因果演进脉络横幅图（替代易报错的 Mermaid 流程图）。"""
    fig = plt.figure(figsize=(12.2, 2.15))
    add_outer_card(fig, pad=0.012)
    ax = fig.add_axes([0.02, 0.04, 0.96, 0.92])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.50, 0.84, chapter_tag, ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_NAVY)

    cxs = [0.135, 0.378, 0.622, 0.865]
    palettes = [
        (C_LIGHT_BLUE, C_BLUE, C_NAVY),
        (C_LIGHT_GREEN, C_GREEN, C_TEAL),
        (C_LIGHT_AMBER, C_AMBER, C_DARK_AMBER),
        (C_LIGHT_VIOLET, C_VIOLET, "#5B21B6"),
    ]
    for i, ((t, s), (fc, ec, tc)) in enumerate(zip(steps_list, palettes)):
        draw_box(ax, cxs[i], 0.39, 0.205, 0.54, t, s, fc=fc, ec=ec, tc=tc, fs=9.8, sub_fs=8.3, lw=1.5)
        if i < 3:
            draw_arrow(ax, cxs[i] + 0.110, 0.39, cxs[i + 1] - 0.110, 0.39, color=C_NAVY, lw=1.7)

    save_clean(fig, filename)


if __name__ == "__main__":
    make_hero_banner()
    make_ch00_roadmap()
    make_ch01_framework()
    make_ch01_quadratic_and_gradcheck()
    make_ch01_broadcasting()
    make_ch02_standardization_and_projection()
    make_ch02_mle_and_lwr()
    make_ch03_framework()
    make_ch03_outlier_and_loss()
    make_ch03_newton_and_explosion()
    make_causal_strip(
        "ch01_causal_roadmap.png",
        "Day 01 本节脉络：从监督学习建模闭环到矩阵微积分与工程梯度校验",
        [
            ("模块一 · 建模闭环与打包", "四要素寻参闭环\n设计矩阵向量化坍缩"),
            ("模块二 · 二次型几何地形", "正交谱分解旋转主轴\n条件数与锯齿震荡"),
            ("模块三 · 矩阵微积分推导", "标量求导形状不变铁律\n一般二次型与迹技巧"),
            ("模块四 · 工程防坑与校验", "广播静默膨胀避坑\n中心差分 U 型误差"),
        ],
    )
    make_causal_strip(
        "ch02_causal_roadmap.png",
        "Day 02 本节脉络：线性回归的优化、几何投影、概率起源与局部非参数化",
        [
            ("模块一 · 梯度下降与标准化", "LMS 到 Mini-batch\n步长红线与 Z-score"),
            ("模块二 · 正规方程几何投影", "样本空间列空间垂足\n奇异破解与尺度陷阱"),
            ("模块三 · 极大似然概率起源", "高斯噪声导出 MSE\n拉普拉斯导出 MAE"),
            ("模块四 · 局部加权回归 LWR", "钟形带宽偏差方差权衡\n参数与非参数选型边界"),
        ],
    )
    make_causal_strip(
        "ch03_causal_roadmap.png",
        "Day 03 本节脉络：从线性回归分类崩溃到逻辑回归、感知机与二阶牛顿法",
        [
            ("模块一 · Sigmoid 与对数几率", "离群点拽偏 OLS 痛点\n对数几率线性拟合本质"),
            ("模块二 · 交叉熵与 MSE 死锁", "伯努利极大似然防溢出\n消除饱和区梯度死锁"),
            ("模块三 · 硬阈值感知机对照", "错题驱动法向量旋转\n不可分无限震荡边界"),
            ("模块四 · 二阶牛顿法与凸性", "海森矩阵证明全局凸\n6 步二次收敛与高维边界"),
        ],
    )
    make_ch04_glm_framework()
    make_ch04_softmax_and_temperature()
    make_ch04_roc_pr_imbalance()
    make_causal_strip(
        "ch04_causal_roadmap.png",
        "Day 04 本节脉络：从多分类 Softmax 与 GLM 指数族大一统到工业排序评估指标",
        [
            ("模块一 · 多分类 Softmax", "平移不变性与防上溢\n交叉熵梯度零跳步求导"),
            ("模块二 · GLM 指数族统一", "对数配分函数矩恒等式\n四大回归分类同源导出"),
            ("模块三 · ROC/PR 与不平衡", "混淆矩阵与查准查全权衡\n极度不平衡下 PR 敏感性"),
            ("模块四 · AUC 手撕与 GAUC", "成对排序概率物理意义\nO(N log N) 秩和法与 GAUC"),
        ],
    )
    print("All 17 high-DPI figures generated successfully.")
