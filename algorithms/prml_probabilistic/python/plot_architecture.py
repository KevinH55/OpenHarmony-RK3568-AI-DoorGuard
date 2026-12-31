"""Generate Figure 4-1: Three-layer post-hoc PRML architecture diagram (300 DPI)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
FIG_OUT = os.path.join(BASE_DIR, "figures", "fig0_architecture.png")
os.makedirs(os.path.dirname(FIG_OUT), exist_ok=True)


def draw_box(ax, x, y, w, h, title, lines, fc, ec, title_fc=None, title_color="white", fs_title=9.2, fs_body=7.8):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.018",
                         facecolor=fc, edgecolor=ec, linewidth=1.6, zorder=2)
    ax.add_patch(box)
    hh = min(0.088, h * 0.28)
    if title_fc:
        hdr = FancyBboxPatch((x, y + h - hh), w, hh, boxstyle="round,pad=0.012,rounding_size=0.015",
                             facecolor=title_fc, edgecolor=ec, linewidth=1.2, zorder=3)
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - hh / 2, title, ha="center", va="center",
                fontsize=fs_title, fontweight="bold", color=title_color, zorder=4)
        body_top = y + h - hh - 0.020
    else:
        ax.text(x + w / 2, y + h - 0.036, title, ha="center", va="center",
                fontsize=fs_title, fontweight="bold", color=ec, zorder=4)
        body_top = y + h - 0.072

    if lines:
        n = len(lines)
        avail = (body_top - y) - 0.018
        step = avail / max(n, 1)
        for i, ln in enumerate(lines):
            ax.text(x + w / 2, body_top - (i + 0.5) * step, ln,
                    ha="center", va="center", fontsize=fs_body, color="#222222", zorder=4)


def arrow(ax, x1, y1, x2, y2, label=None, lx=None, ly=None, color="#334155", ls="-", rad=0.0):
    ar = FancyArrowPatch((x1, y1), (x2, y2),
                         connectionstyle=f"arc3,rad={rad}",
                         arrowstyle="-|>,head_length=6.5,head_width=3.6",
                         color=color, linewidth=1.6, linestyle=ls, zorder=5)
    ax.add_patch(ar)
    if label:
        tx = (x1 + x2) / 2 if lx is None else lx
        ty = (y1 + y2) / 2 if ly is None else ly
        ax.text(tx, ty, label, ha="center", va="center", fontsize=7.6, color=color,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.90), zorder=6)


def main():
    fig, ax = plt.subplots(figsize=(11.6, 4.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # Top: Frozen RK3568 Edge Front-end
    draw_box(
        ax, 0.025, 0.74, 0.95, 0.22,
        title="端侧冻结 NPU 感知前端（Rockchip RK3568 · 1.0 TOPS · 免重训静态执行图）",
        lines=[
            "实时门禁视频帧 (640×480)  →  RetinaFace-320 INT8 人脸框检测 (22.4 ms)  →  ResNet-18 ArcFace INT8 嵌入提取 (15.9 ms)",
            "输出原始未归一化 512 维特征 $x_{\\mathrm{raw}}$、模长质量代理 $q_n = \\ln\\|x_{\\mathrm{raw}}\\|_2$ 及含噪检测框观测 $y_t = [c_x, c_y, w, h]^\\top$"
        ],
        fc="#f1f5f9", ec="#334155", title_fc="#334155", fs_title=9.5, fs_body=8.2,
    )

    # Bottom-Left: Layer 1 — Space Layer (ARD-HST-PLDA)
    draw_box(
        ax, 0.025, 0.16, 0.280, 0.43,
        title="空间表示层：ARD-HST-PLDA",
        lines=[
            "PRML Ch.2.3.7 / Ch.10 / Ch.12.2",
            "$x_n \\sim \\mathcal{N}(\\mu + F h_c,\\; s(q_n) u_n^{-1} \\Sigma)$",
            "• PX-EM 稳定变分推断，零违例收敛",
            "• 模长缩放 $s(q_n)=\\exp(\\beta_1^* q_n)$ 解耦异方差",
            "• ARD 自动剪枝 ($512\\to 97$, 5.28× 压缩)",
            "• 免求逆 O($M^*$) 精确重尾似然比 $\\ell_{\\mathrm{LLR}}$"
        ],
        fc="#eff6ff", ec="#1f6fb2", title_fc="#1f6fb2", fs_title=8.7, fs_body=7.3,
    )

    # Bottom-Center: Layer 2 — Decision Layer (UP-BLR + Ternary Reject)
    draw_box(
        ax, 0.375, 0.16, 0.285, 0.43,
        title="概率决策层：UP-BLR 三元拒识",
        lines=[
            "PRML Ch.1.5.3 / Ch.4.5 Laplace-Probit",
            "$\\sigma_{\\mathrm{tot}}^2 = \\phi^\\top S_N \\phi + \\lambda_{\\mathrm{ale}} \\sigma_{\\mathrm{ale}}^2$",
            "• 耦合认识不确定性与偶然不确定性",
            "• 退化域偏移自动收缩过度自信 NLL",
            "• 非对称门禁代价解析拒识区间 $[\\theta_L^*, \\theta_H^*]$",
            "• 10% 拒识即可压降剩余错误率至 <1.5%"
        ],
        fc="#fef2f2", ec="#c0392b", title_fc="#c0392b", fs_title=8.7, fs_body=7.3,
    )

    # Bottom-Right: Layer 3 — Temporal Layer (VB-tLDS)
    draw_box(
        ax, 0.715, 0.16, 0.260, 0.43,
        title="时序跟踪层：VB-tLDS 滤波",
        lines=[
            "PRML Ch.13.3 LDS + Ch.10 变分推断",
            "$y_t \\mid z_t, \\omega_t \\sim \\mathcal{N}(H z_t,\\; R / \\omega_t)$",
            "• 6 维匀速状态 + Student-t 观测噪声",
            "• 在线定点迭代同步估计 $z_t$ 与 $E[\\omega_t]$",
            "• 模糊野值帧放大 $R_{\\mathrm{eff}}$，抑制拖尾",
            "• RK3568 C++ 实测仅 6.06 $\\mu$s / 帧"
        ],
        fc="#f5f3ff", ec="#6d28d9", title_fc="#6d28d9", fs_title=8.7, fs_body=7.3,
    )

    # Arrows
    arrow(ax, 0.165, 0.725, 0.165, 0.605, label="512D 特征 $x_n$ 与模长 $q_n$", lx=0.165, ly=0.668, color="#1f6fb2")
    arrow(ax, 0.318, 0.375, 0.362, 0.375, color="#c0392b")
    ax.text(0.340, 0.445, "$\\ell_{\\mathrm{LLR}}$\n$\\sigma_{\\mathrm{ale}}^2$", ha="center", va="center",
            fontsize=7.4, color="#c0392b", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.92), zorder=6)
    arrow(ax, 0.845, 0.725, 0.845, 0.605, label="含噪人脸框观测 $y_t$", lx=0.845, ly=0.668, color="#6d28d9", ls="--")

    # Output decision badges along the bottom
    ax.text(0.517, 0.055, "放行 $a_1$ ($p_{\\mathrm{dual}}>\\theta_H^*$) | 拒识 $a_r$ ($[\\theta_L^*,\\theta_H^*]$) | 拒绝 $a_0$ ($p_{\\mathrm{dual}}<\\theta_L^*$)",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="#0f766e",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#ecfdf5", edgecolor="#0f766e", lw=1.1), zorder=6)
    arrow(ax, 0.517, 0.148, 0.517, 0.095, color="#0f766e")

    # Stable bbox feedback badge from VB-tLDS
    ax.text(0.845, 0.055, "稳态人脸框输出 $\\hat{z}_t$ (RMSE 3.22 px)",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="#6d28d9",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#f5f3ff", edgecolor="#6d28d9", lw=1.1), zorder=6)
    arrow(ax, 0.845, 0.148, 0.845, 0.095, color="#6d28d9")

    # Compact gallery storage badge from Layer 1
    ax.text(0.165, 0.055, "紧致端侧底库 ($M^*\\approx 97$, 388 B/人)",
            ha="center", va="center", fontsize=7.4, fontweight="bold", color="#1f6fb2",
            bbox=dict(boxstyle="round,pad=0.24", facecolor="#eff6ff", edgecolor="#1f6fb2", lw=1.1), zorder=6)
    arrow(ax, 0.165, 0.148, 0.165, 0.095, color="#1f6fb2")

    fig.savefig(FIG_OUT, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print("Saved", FIG_OUT)


if __name__ == "__main__":
    main()
