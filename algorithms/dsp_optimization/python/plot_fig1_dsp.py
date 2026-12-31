import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'dejavusans'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def make_fig1_dsp_model():
    """Fig 1: Modern DSP Signal-Flow, State-Space Filtering & Statistical Detection Model"""
    fig, ax = plt.subplots(figsize=(10.5, 4.15))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.15)
    ax.axis('off')

    # Three clean conceptual DSP bands
    # Band 1 (Top): Signal Acquisition, Quantization & State-Space Filtering
    ax.add_patch(FancyBboxPatch((0.18, 2.25), 10.14, 1.72, boxstyle="round,pad=0.04,rounding_size=0.11",
                                facecolor='#F8FAFC', edgecolor='#475569', linewidth=1.1, linestyle='--'))
    ax.text(0.35, 3.77, "阶段一：离散随机信号预处理与状态空间卡尔曼滤波",
            fontsize=8.9, fontweight='bold', color='#1E293B')

    # Band 2 (Bottom): Matched Filtering & Statistical Hypothesis Testing
    ax.add_patch(FancyBboxPatch((0.18, 0.22), 10.14, 1.72, boxstyle="round,pad=0.04,rounding_size=0.11",
                                facecolor='#FFFBEB', edgecolor='#B45309', linewidth=1.1, linestyle='--'))
    ax.text(0.35, 1.74, "阶段二：超球面匹配滤波与统计假设检验判决",
            fontsize=8.9, fontweight='bold', color='#92400E')

    def draw_box(x, y, w, h, title, sub, fc, ec, tc='#0F172A'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.09",
                                    facecolor=fc, edgecolor=ec, linewidth=1.3))
        ax.text(x + w/2, y + h*0.66, title, ha='center', va='center', fontsize=8.6, fontweight='bold', color=tc)
        ax.text(x + w/2, y + h*0.26, sub, ha='center', va='center', fontsize=7.3, color='#334155')

    def draw_arrow(x1, y1, x2, y2, color='#334155', lw=1.35):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                     arrowstyle='-|>,head_length=5,head_width=3',
                                     color=color, linewidth=lw))

    def draw_poly(pts, color='#334155', lw=1.35):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs[:-1], ys[:-1], color=color, linewidth=lw, solid_capstyle='round', solid_joinstyle='round')
        draw_arrow(pts[-2][0], pts[-2][1], pts[-1][0], pts[-1][1], color=color, lw=lw)

    # Row 1 boxes (y=2.45..3.48)
    draw_box(0.40, 2.48, 2.05, 0.96, "含噪图像序列输入", "二维离散采样 $I(x,y,k)$\n抗混叠重采样 / INT8 量化", '#FFFFFF', '#475569')
    draw_box(2.82, 2.48, 2.05, 0.96, "直流偏置与动态校正", "零均值归一化 $\\tilde{I}=(I-\\mu)/\\sigma$\n抑制激活饱和与量化噪声", '#EFF6FF', '#2563EB', '#1E3A8A')
    draw_box(5.24, 2.48, 2.15, 0.96, "目标观测与状态建模", "RetinaFace 观测 $\\mathbf{y}(k)$\n过程噪 $\\mathbf{v}_1$ / 观测噪 $\\mathbf{v}_2$", '#FFFFFF', '#475569')
    draw_box(7.76, 2.48, 2.32, 0.96, "6 维卡尔曼滤波器", "新息更新 + Riccati 递归\n输出最优 LMMSE 框 $\\hat{\\mathbf{x}}(k|k)$", '#FEF3C7', '#D97706', '#92400E')

    # Row 2 boxes (y=0.44..1.40)
    draw_box(0.40, 0.46, 2.05, 0.96, "注册特征模板库", "512 维单位向量 $\\mathbf{g}_i$\n$\\|\\mathbf{g}_i\\|_2 = 1$", '#FFFFFF', '#64748B')
    draw_box(2.82, 0.46, 2.25, 0.96, "超球面归一化匹配滤波", "相关统计量 $T_k = \\mathbf{g}_i^T \\mathbf{f}_k$\n白噪下最大输出 SNR", '#FEF3C7', '#D97706', '#92400E')
    draw_box(5.44, 0.46, 2.25, 0.96, "多帧似然比统计融合", "$N$ 帧均值 $\\bar{T}_N$ 与 AR(1) 相关\n等效方差按 $\\sigma_{\\mathrm{eff}}^2(N,\\rho)$ 收缩", '#FEE2E2', '#DC2626', '#991B1B')
    draw_box(8.06, 0.46, 2.02, 0.96, "贝叶斯 / NP 准则判决", "约束 $P_F \\leq \\alpha$ 最大化 $P_D$\n输出 $H_1$(通过) / $H_0$(拒识)", '#DCFCE7', '#16A34A', '#166534')

    # Row 1 horizontal arrows
    draw_arrow(2.45, 2.96, 2.82, 2.96)
    draw_arrow(4.87, 2.96, 5.24, 2.96)
    draw_arrow(7.39, 2.96, 7.76, 2.96)

    # Inter-stage orthogonal corridor y=2.09 (completely clear between bands!)
    draw_poly([(8.92, 2.48), (8.92, 2.09), (3.94, 2.09), (3.94, 1.42)], color='#B45309', lw=1.45)
    ax.text(6.43, 2.09, "稳定 ROI 裁剪 → MobileFaceNet 特征向量序列 $\\mathbf{f}_k$（L2 归一化）",
            ha='center', va='center', fontsize=7.6, color='#92400E',
            bbox=dict(boxstyle='round,pad=0.16', facecolor='white', edgecolor='#F59E0B', lw=0.8))

    # Row 2 horizontal arrows
    draw_arrow(2.45, 0.94, 2.82, 0.94)
    draw_arrow(5.07, 0.94, 5.44, 0.94)
    draw_arrow(7.69, 0.94, 8.06, 0.94)

    plt.tight_layout(pad=0.2)
    out_path = os.path.join(OUT_DIR, "fig1_dsp_model.png")
    plt.savefig(out_path, bbox_inches='tight')
    plt.close()
    print("Saved:", out_path)


if __name__ == "__main__":
    make_fig1_dsp_model()
