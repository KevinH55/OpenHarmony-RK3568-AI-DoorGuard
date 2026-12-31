"""
Generate 5 publication-grade 300-DPI composite Chinese figures for the 10-page PRML course paper.
Style: clean academic palette (Okabe-Ito / Nature-inspired), Microsoft YaHei CJK typography,
clear subfigure labels (a)(b)(c), zero overlapping labels, crisp vector-like 300 DPI PNGs.

Outputs in ../figures/:
  fig1_latent_ard.png       — Exp 1: PCA EVR/Acc-Dim tradeoff + ARD energy pruning + ELBO & E[u] vs norm
  fig2_gmm_degradation.png  — Exp 2: Non-Gaussian score dist + BIC/VB-GMM pruning + real degradation curves
  fig3_roc_calibration.png  — Exp 3: ROC (with low-FAR inset) + Reliability calibration diagram (Clean & Shift)
  fig4_reject_seqes.png     — Exp 4: Risk-Coverage + Asymmetric Bayes Risk + UW-SeqES latency vs accuracy/FAR
  fig5_vb_tlds_tracking.png — Exp 5: 60-frame real RK3568 trajectory + framewise error + E[w_t] & nu sensitivity
"""

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.stats import norm as sp_norm
from sklearn.metrics import roc_curve

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES_DIR = os.path.join(BASE_DIR, "results")
FIG_DIR = os.path.join(BASE_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Configure CJK font & clean academic styling
plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "Noto Sans SC", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# Academic colorblind-safe palette
C_BLUE = "#1f6fb2"
C_ORANGE = "#d95f02"
C_GREEN = "#1b9e77"
C_RED = "#c0392b"
C_PURPLE = "#7570b3"
C_GRAY = "#666666"
C_GOLD = "#e6ab02"
C_CYAN = "#17a2b8"


def plot_fig1(exp1, art):
    fig = plt.figure(figsize=(11.2, 7.6))
    gs = GridSpec(2, 2, hspace=0.34, wspace=0.26)

    # (a) Latent dimension tradeoff: EVR & EER/AUC across PCA / PCA-W / PPCA vs ARD-HST-PLDA
    ax = fig.add_subplot(gs[0, 0])
    dims = [16, 32, 64, 96, 128, 192, 256, 384, 512]
    evr = [exp1["pca_evr_cum_mean"][d - 1] * 100.0 for d in dims]
    auc_pca = [exp1["pca_family"]["pca"][str(d)]["auc"]["mean"] for d in dims]
    auc_pw = [exp1["pca_family"]["pca_w"][str(d)]["auc"]["mean"] for d in dims]
    auc_pp = [exp1["pca_family"]["ppca"][str(d)]["auc"]["mean"] for d in dims]
    auc_ard = exp1["plda_variants"]["ARD-HST-PLDA"]["auc"]["mean"]
    m_ard = exp1["ard_stats"]["m_active_mean"]

    ax.plot(dims, auc_pca, "o-", color=C_GRAY, lw=1.6, ms=4.5, label="PCA (余弦)")
    ax.plot(dims, auc_pp, "s-", color=C_BLUE, lw=1.6, ms=4.5, label="PPCA 后验均值")
    ax.plot(dims, auc_pw, "^-", color=C_CYAN, lw=1.6, ms=4.5, label="PCA-Whitening")
    ax.scatter([m_ard], [auc_ard], color=C_RED, s=110, zorder=6, marker="*", label=f"ARD-HST-PLDA (自动 M*={m_ard:.1f})")
    ax.axhline(exp1["raw512_int8"]["auc"]["mean"], color=C_GRAY, ls=":", lw=1.2, label="512D 原始余弦")
    ax.set_xlabel("潜空间维度 M")
    ax.set_ylabel("10折平均 AUC")
    ax.set_title("(a) 潜空间维度与验证性能权衡（INT8 实机）")
    ax.set_xscale("log", base=2)
    ax.set_xticks(dims)
    ax.set_xticklabels([str(d) for d in dims])
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(dims, evr, "--", color=C_ORANGE, lw=1.2, alpha=0.8)
    ax2.set_ylabel("累计方差解释率 EVR (%)", color=C_ORANGE)
    ax2.tick_params(axis="y", labelcolor=C_ORANGE)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)

    # (b) ARD eigenvalue / relevance spectrum (Fold 0)
    ax = fig.add_subplot(gs[0, 1])
    psi = np.array(exp1["fold0_psi"])
    psi_rel = psi / (psi.max() + 1e-12)
    cum_e = np.cumsum(psi) / (np.sum(psi) + 1e-12) * 100.0
    m_idx = np.arange(1, len(psi) + 1)
    m_act = exp1["ard_stats"]["m_active_per_fold"][0]
    colors = [C_BLUE if i < m_act else "#c8d0d8" for i in range(len(psi))]
    ax.bar(m_idx, psi_rel, color=colors, width=0.9, edgecolor="none", label="归一化模态能量 $\\psi_m / \\psi_1$")
    ax.axvline(m_act + 0.5, color=C_RED, ls="--", lw=1.4, label=f"90% 能量截断 ($M^*$={m_act}/{len(psi)})")
    ax.set_xlabel("广义特征模态索引 $m$（按 $\\psi_m$ 降序）")
    ax.set_ylabel("归一化判别能量 $\\psi_m / \\psi_1$")
    ax.set_title("(b) ARD 广义判别谱与自动截断（Fold 0）")
    ax.set_xlim(0, len(psi) + 1)
    ax_e = ax.twinx()
    ax_e.spines["top"].set_visible(False)
    ax_e.plot(m_idx, cum_e, "-", color=C_ORANGE, lw=1.5, label="累计能量 (%)")
    ax_e.axhline(90.0, color=C_ORANGE, ls=":", lw=1.0, alpha=0.8)
    ax_e.set_ylabel("累计判别能量 (%)", color=C_ORANGE)
    ax_e.tick_params(axis="y", labelcolor=C_ORANGE)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_e.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", frameon=True, framealpha=0.92, fontsize=7.4)

    # (c) Variational EM ELBO monotonicity curve (Fold 0)
    ax = fig.add_subplot(gs[1, 0])
    elbo = np.array(exp1["fold0_elbo"])
    iters = np.arange(1, len(elbo) + 1)
    ax.plot(iters, elbo / 1e7, "o-", color=C_GREEN, lw=2.0, ms=4.2, label="PX-EM 变分下界 ELBO (Fold 0)")
    ax.set_xlabel("变分 EM 迭代轮次")
    ax.set_ylabel("ELBO (×10⁷)")
    ax.set_title("(c) ARD-HST-PLDA 变分 EM 收敛（违例数=0）")
    ax.text(0.46, 0.16,
            f"10折均值超参数:\n  $\\nu$ = {exp1['ard_stats']['nu_mean']:.0f} (PX-EM)\n  $\\hat{{\\beta}}_1$ = {exp1['ard_stats']['beta1_mean']:.4f}\n  有效潜维 $M^*$ = {m_ard:.1f}±{exp1['ard_stats']['m_active_std']:.1f}\n  压缩比 = {512/(m_ard+1):.2f}×",
            transform=ax.transAxes, fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#f4f8f6", edgecolor=C_GREEN, alpha=0.92))
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    # (d) E[u_n] vs raw embedding norm: StudentT-only (het=0) vs ARD-HST (het=1)!
    ax = fig.add_subplot(gs[1, 1])
    eu_het = np.array(exp1["fold0_train_eu"])
    eu_t = np.array(exp1["fold0_train_eu_t_only"])
    rnorm = np.array(exp1["fold0_train_norm"])
    rho_het = exp1["fold0_eu_vs_norm_spearman"]
    rho_t = exp1["fold0_eu_t_only_vs_norm_spearman"]
    rng = np.random.default_rng(0)
    sel = rng.choice(len(eu_het), size=min(1800, len(eu_het)), replace=False)
    ax.scatter(rnorm[sel], eu_t[sel], s=6, alpha=0.18, color=C_BLUE, edgecolors="none")
    ax.scatter(rnorm[sel], eu_het[sel], s=6, alpha=0.18, color=C_RED, edgecolors="none")
    bins = np.quantile(rnorm, np.linspace(0, 1, 11))
    bx, by_t, by_h = [], [], []
    for i in range(10):
        m = (rnorm >= bins[i]) & (rnorm <= bins[i + 1])
        if np.sum(m) > 20:
            bx.append(np.median(rnorm[m]))
            by_t.append(np.median(eu_t[m]))
            by_h.append(np.median(eu_het[m]))
    ax.plot(bx, by_t, "o-", color=C_BLUE, lw=2.0, ms=4.8, label=f"仅重尾 StudentT (het=0, ρ={rho_t:+.3f})")
    ax.plot(bx, by_h, "s-", color=C_RED, lw=2.0, ms=4.8, label=f"重尾+异方差 ARD-HST (het=1, ρ={rho_het:+.3f})")
    ax.set_xlabel("未归一化特征模长 $\\|x_{\\mathrm{raw}}\\|_2$（质量代理）")
    ax.set_ylabel("重尾后验精度期望 $E[u_n]$")
    ax.set_title("(d) 异方差 s(q) 解耦质量因素验证（Fold 0）")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.savefig(os.path.join(FIG_DIR, "fig1_latent_ard.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig2(exp1, exp2, art):
    fig = plt.figure(figsize=(11.4, 7.6))
    gs = GridSpec(2, 2, hspace=0.34, wspace=0.25)

    y = art["y_all"]
    cos_s = art["cos_raw_int8"]
    s0, s1 = cos_s[y == 0], cos_s[y == 1]

    # (a) Non-Gaussian empirical distribution vs Single Gaussian & VB-GMM hint
    ax = fig.add_subplot(gs[0, 0])
    xs = np.linspace(-0.2, 1.0, 400)
    ax.hist(s0, bins=40, density=True, color=C_BLUE, alpha=0.35, edgecolor="white", label="冒充者 $H_0$ (实测 3000 对)")
    ax.hist(s1, bins=40, density=True, color=C_ORANGE, alpha=0.35, edgecolor="white", label="合法用户 $H_1$ (实测 3000 对)")
    ax.plot(xs, sp_norm.pdf(xs, s0.mean(), s0.std()), "--", color=C_BLUE, lw=1.6, label="单高斯拟合 $H_0$")
    ax.plot(xs, sp_norm.pdf(xs, s1.mean(), s1.std()), "--", color=C_ORANGE, lw=1.6, label="单高斯拟合 $H_1$")
    # Annotate skewness/kurtosis
    so = exp1["stats_overview"]
    ax.text(0.69, 0.72,
            f"$H_1$ 偏度={so['pos_skew']:.2f}\n$H_1$ 峰度={so['pos_kurt']:.2f}\nShapiro $p$={so['pos_shapiro_p']:.1e}",
            transform=ax.transAxes, fontsize=7.6,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fff8f0", edgecolor=C_ORANGE, alpha=0.92))
    ax.set_xlabel("RK3568 INT8 512D 余弦相似度")
    ax.set_ylabel("概率密度")
    ax.set_title("(a) 6,000 对 LFW 相似度分布与非高斯失配检验")
    ax.set_ylim(0, 4.75)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.3)

    # (b) EM-GMM BIC curve + VB-GMM automatic Dirichlet weight pruning (Fold 0)
    ax = fig.add_subplot(gs[0, 1])
    g0 = exp2["gmm_sample_fold0"]
    k_idx = np.arange(1, len(g0["vb_weights0"]) + 1)
    w_bar = 0.36
    ax.bar(k_idx - w_bar / 2, np.sort(g0["vb_weights0"])[::-1], width=w_bar, color=C_BLUE, label=f"VB-GMM $H_0$ 权值 (有效 $K$={g0['vb_k0']})")
    ax.bar(k_idx + w_bar / 2, np.sort(g0["vb_weights1"])[::-1], width=w_bar, color=C_ORANGE, label=f"VB-GMM $H_1$ 权值 (有效 $K$={g0['vb_k1']})")
    ax.axhline(0.02, color=C_RED, ls="--", lw=1.1, label="有效分量剪枝阈值 0.02")
    ax.set_xlabel("混合分量编号（按后验权重降序，$K_{\\max}=8$）")
    ax.set_ylabel("Dirichlet 混合权重 $\\pi_k$")
    ax.set_title("(b) 变分贝叶斯 VB-GMM 自动分量剪枝")
    ax.set_xticks(k_idx)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    # (c) Real RK3568 degradation stress test: AUC
    ax = fig.add_subplot(gs[1, 0])
    conds = ["clean", "blur_mild", "blur_mod", "blur_sev", "motion_blur", "lowlight", "occlude"]
    clabels = ["清晰\n(基准)", "轻度模糊\nr=1.5", "中度模糊\nr=2.8", "重度模糊\nr=4.2", "运动模糊\nL=13", "低照度\nγ=2.4", "口罩遮挡\n30%"]
    x = np.arange(len(conds))
    for m, col, mk, ls in [
        ("512D Cosine", C_GRAY, "o", "--"),
        ("Gaussian-PLDA", C_BLUE, "s", "-."),
        ("StudentT-PLDA", C_CYAN, "^", "-"),
        ("ARD-HST-PLDA", C_RED, "*", "-"),
    ]:
        vals = [exp2["degradation"][c][m]["auc"] for c in conds]
        ax.plot(x, vals, marker=mk, color=col, ls=ls, lw=1.9 if m == "ARD-HST-PLDA" else 1.5,
                ms=8.5 if mk == "*" else 5.0, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=7.6)
    ax.set_ylabel("AUC（1,000 对实机跨折压力集）")
    ax.set_title("(c) 真实门禁退化压力下的 AUC 抗衰减对比")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.8)

    # (d) Real RK3568 degradation stress test: TAR@FAR=0.1%
    ax = fig.add_subplot(gs[1, 1])
    w_b = 0.24
    for j, (m, col) in enumerate([
        ("512D Cosine", "#9aa5b1"),
        ("Gaussian-PLDA", C_BLUE),
        ("ARD-HST-PLDA", C_RED),
    ]):
        vals = [exp2["degradation"][c][m]["tar_far_1e3"] * 100.0 for c in conds]
        ax.bar(x + (j - 1) * w_b, vals, width=w_b, color=col, label=m)
    ax.set_xticks(x)
    ax.set_xticklabels(clabels, fontsize=7.6)
    ax.set_ylabel("TAR @ FAR=0.1% (%)")
    ax.set_title("(d) 严苛虚警约束下高安全召回率抗退化对比")
    ax.set_ylim(0, 86)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.8)

    fig.savefig(os.path.join(FIG_DIR, "fig2_gmm_degradation.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig3(exp3, art):
    fig = plt.figure(figsize=(11.4, 4.6))
    gs = GridSpec(1, 3, wspace=0.28, width_ratios=[1.15, 1.0, 0.95])
    y = art["y_all"]

    # (a) ROC curves with low-FAR zoom inset
    ax = fig.add_subplot(gs[0, 0])
    roc_items = [
        ("Cosine+Sigmoid", "prob_cos", C_GRAY, "--", 1.4),
        ("LDA", "prob_lda", C_CYAN, ":", 1.4),
        ("MAP-LR", "prob_maplr", C_BLUE, "-.", 1.5),
        ("RBF-SVM", "prob_rsvm", C_GREEN, "-", 1.5),
        ("GPC (Laplace)", "prob_gpc", C_PURPLE, "-", 1.4),
        ("GBDT", "prob_gbdt", C_GOLD, "-", 1.4),
        ("UP-BLR (Proposed)", "prob_upblr", C_RED, "-", 2.2),
    ]
    for label, key, col, ls, lw in roc_items:
        fpr, tpr, _ = roc_curve(y, art[key])
        auc = exp3["methods"][label]["auc"]["mean"]
        ax.plot(fpr, tpr, ls=ls, color=col, lw=lw, label=f"{label.replace(' (Proposed)', '')} ({auc:.4f})")
    ax.set_xlabel("虚警率 FAR (FPR)")
    ax.set_ylabel("通过率 TAR (TPR)")
    ax.set_title("(a) 10折平均 ROC 曲线（实机 INT8）")
    ax.set_xlim(-0.01, 0.45)
    ax.set_ylim(0.55, 1.01)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=6.9)

    # Low-FAR inset
    ax_ins = ax.inset_axes([0.42, 0.40, 0.54, 0.34])
    for label, key, col, ls, lw in roc_items:
        if label in ("Cosine+Sigmoid", "MAP-LR", "RBF-SVM", "UP-BLR (Proposed)"):
            fpr, tpr, _ = roc_curve(y, art[key])
            ax_ins.semilogx(np.maximum(fpr, 1e-4), tpr, ls=ls, color=col, lw=lw)
    ax_ins.set_xlim(8e-4, 0.05)
    ax_ins.set_ylim(0.55, 0.96)
    ax_ins.set_title("低 FAR 局部放大", fontsize=7.0)
    ax_ins.tick_params(labelsize=6.5)
    ax_ins.grid(True, alpha=0.25)

    # (b) Reliability Calibration Diagram (Clean 10-fold)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot([0, 1], [0, 1], "k--", lw=1.1, label="理想校准 (y = x)")
    for label, col, mk in [
        ("Cosine+Sigmoid", C_GRAY, "o"),
        ("MAP-LR", C_BLUE, "s"),
        ("BLR-Single (Laplace)", C_ORANGE, "^"),
        ("UP-BLR (Proposed)", C_RED, "D"),
    ]:
        r = exp3["methods"][label]
        conf = np.array(r["reliability_conf"], dtype=float)
        acc = np.array(r["reliability_acc"], dtype=float)
        cnt = np.array(r["reliability_cnt"], dtype=int)
        valid = (~np.isnan(conf)) & (cnt >= 15)
        ece = r["ece"]["mean"]
        ax.plot(conf[valid], acc[valid], f"{mk}-", color=col, lw=1.6, ms=4.5,
                label=f"{label.replace(' (Proposed)','').replace(' (Laplace)','')} (ECE={ece:.4f})")
    ax.set_xlabel("预测置信度 $P(H_1 \\mid \\phi)$")
    ax.set_ylabel("实测经验正确率")
    ax.set_title("(b) 概率校准可靠性图（Reliability Diagram）")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.2)

    # (c) Shifted / Degraded Calibration (NLL reduction by dual uncertainty!)
    ax = fig.add_subplot(gs[0, 2])
    s_conds = ["blur_mod", "motion_blur", "lowlight", "occlude"]
    s_labels = ["中度模糊", "运动模糊", "低照度", "口罩遮挡"]
    xx = np.arange(len(s_conds))
    wb = 0.26
    for j, (k, lbl, col) in enumerate([
        ("MAP-LR", "MAP-LR", C_BLUE),
        ("BLR-Single", "单源 BLR", C_ORANGE),
        ("UP-BLR", "双源 UP-BLR", C_RED),
    ]):
        vals = [exp3["shifted_calibration"][c][k]["nll"] for c in s_conds]
        ax.bar(xx + (j - 1) * wb, vals, width=wb, color=col, label=lbl)
    ax.set_xticks(xx)
    ax.set_xticklabels(s_labels, fontsize=8.0)
    ax.set_ylabel("分布偏移测试 NLL（越低越好）")
    ax.set_title("(c) 退化域偏移下双源不确定性校准")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.4)

    fig.savefig(os.path.join(FIG_DIR, "fig3_roc_calibration.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig4(exp4):
    fig = plt.figure(figsize=(11.4, 7.6))
    gs = GridSpec(2, 2, hspace=0.35, wspace=0.25)

    # (a) Risk-Coverage: Residual Error vs Abstain Rate
    ax = fig.add_subplot(gs[0, 0])
    rc = exp4["risk_coverage"]
    for label, col, ls, lw in [
        ("Cosine+Sigmoid", C_GRAY, "--", 1.5),
        ("MAP-LR", C_BLUE, "-.", 1.6),
        ("BLR-Single (Laplace)", C_ORANGE, "-", 1.6),
        ("UP-BLR (Proposed)", C_RED, "-", 2.2),
    ]:
        rr = np.array(rc[label]["rej_rates"]) * 100.0
        er = np.array(rc[label]["err"]) * 100.0
        ax.plot(rr, er, ls=ls, color=col, lw=lw, label=label.replace(" (Proposed)", "").replace(" (Laplace)", ""))
    ax.set_xlabel("不确定性拒识率 (%)")
    ax.set_ylabel("覆盖样本剩余错误率 (%)")
    ax.set_title("(a) Risk-Coverage 错误率下降曲线")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # (b) Expected Bayes Risk under asymmetric costs C_FA in {10, 50, 100}
    ax = fig.add_subplot(gs[0, 1])
    rct = exp4["reject_cost_table"]
    x = np.arange(len(rct))
    clbls = [f"C_FA={int(r['c_fa'])}\n(θ_H={r['theta_h']:.4f})" for r in rct]
    wb = 0.20
    for j, (label, col) in enumerate([
        ("Cosine+Sigmoid", "#9aa5b1"),
        ("MAP-LR", C_BLUE),
        ("BLR-Single (Laplace)", C_ORANGE),
        ("UP-BLR (Proposed)", C_RED),
    ]):
        vals = [r[label]["risk"] for r in rct]
        ax.bar(x + (j - 1.5) * wb, vals, width=wb, color=col, label=label.replace(" (Proposed)", "").replace(" (Laplace)", ""))
    ax.set_xticks(x)
    ax.set_xticklabels(clbls, fontsize=8.2)
    ax.set_ylabel("平均期望贝叶斯总风险（越低越好）")
    ax.set_title("(b) 非对称代价三元拒识期望风险对比")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.6)

    # (c) Sequential Early Stopping: Avg Frames vs Accuracy (corrupt_f1_f3: motion_blur + lowlight!)
    ax = fig.add_subplot(gs[1, 0])
    sc_data = exp4["sequential_early_stopping"]["corrupt_f1_f3"]
    style_map = {
        "Single-Frame Cosine": (C_GRAY, "o", 70),
        "Fixed-3 Equal Cosine": (C_GRAY, "s", 70),
        "Fixed-5 Equal Cosine": (C_GRAY, "^", 70),
        "Single-Frame UP-BLR": (C_BLUE, "o", 80),
        "Fixed-3 Equal MAP-LR": (C_ORANGE, "s", 80),
        "Fixed-5 Equal MAP-LR": (C_ORANGE, "^", 80),
        "Fixed-5 UW-UP-BLR": (C_GREEN, "^", 90),
        "SeqES-Equal (MAP-LR)": (C_PURPLE, "D", 90),
        "UW-SeqES (Proposed)": (C_RED, "*", 200),
    }
    offsets = {
        "Single-Frame Cosine":  (0.10, -0.35, "left"),
        "Single-Frame UP-BLR":  (0.10, -0.55, "left"),
        "SeqES-Equal (MAP-LR)": (0.12, -0.50, "left"),
        "UW-SeqES (Proposed)":  (0.12,  0.45, "left"),
        "Fixed-3 Equal Cosine": (0.00, -1.15, "center"),
        "Fixed-3 Equal MAP-LR": (0.00,  0.65, "center"),
        "Fixed-5 Equal Cosine": (0.00, -1.15, "center"),
        "Fixed-5 Equal MAP-LR": (-0.12, 0.70, "right"),
        "Fixed-5 UW-UP-BLR":    (-0.14,-0.75, "right"),
    }
    for r in sc_data:
        m = r["method"]
        if m not in style_map:
            continue
        col, mk, sz = style_map[m]
        ax.scatter([r["avg_frames"]], [r["acc"] * 100.0], color=col, marker=mk, s=sz, zorder=5, edgecolor="white", linewidth=0.5)
        dx, dy, ha = offsets[m]
        short = m.replace(" (Proposed)", "").replace("Equal ", "Eq-").replace("Single-Frame ", "1F ")
        ax.annotate(short, (r["avg_frames"], r["acc"] * 100.0),
                    xytext=(r["avg_frames"] + dx, r["acc"] * 100.0 + dy),
                    fontsize=6.8, ha=ha, color=col if m == "UW-SeqES (Proposed)" else "#222222",
                    fontweight="bold" if "UW-SeqES" in m else "normal")
    ax.set_xlabel("平均鉴权帧数（RK3568 实测 41.0 ms/帧）")
    ax.set_ylabel("含脏帧序列准确率 (%)")
    ax.set_title("(c) 脏帧污染序列：平均延迟 vs 识别准确率")
    ax.set_xlim(0.7, 5.55)
    ax.set_ylim(82.0, 99.0)

    # (d) Stopping frame distribution histogram for UW-SeqES (clean vs contaminated)
    ax = fig.add_subplot(gs[1, 1])
    t_idx = np.arange(1, 6)
    def get_dist(scen):
        for r in exp4["sequential_early_stopping"][scen]:
            if r["method"] == "UW-SeqES (Proposed)":
                d = np.array(r["stop_dist"], dtype=float)
                return d / np.sum(d) * 100.0, r["avg_frames"]
    d_clean, af_c = get_dist("clean_5f")
    d_corr, af_k = get_dist("corrupt_f1_f3")
    wb = 0.36
    ax.bar(t_idx - wb / 2, d_clean, width=wb, color=C_GREEN, label=f"清晰序列 (均值 {af_c:.2f} 帧)")
    ax.bar(t_idx + wb / 2, d_corr, width=wb, color=C_RED, label=f"脏帧污染 f1/f3 (均值 {af_k:.2f} 帧)")
    ax.set_xticks(t_idx)
    ax.set_xticklabels([f"第 {i} 帧" for i in t_idx])
    ax.set_ylabel("序列早停占比 (%)")
    ax.set_title("(d) UW-SeqES 自适应早停帧数分布")
    ax.set_ylim(0, 68)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    fig.savefig(os.path.join(FIG_DIR, "fig4_reject_seqes.png"), bbox_inches="tight")
    plt.close(fig)


def plot_fig5(exp5):
    fig = plt.figure(figsize=(11.4, 7.6))
    gs = GridSpec(2, 2, hspace=0.35, wspace=0.26)

    frames = np.array(exp5["frames"])
    true_y = np.array(exp5["true_y"])
    raw_y = np.array(exp5["raw_y"])
    kf_y = np.array(exp5["kf_lds"])
    vb_y = np.array(exp5["vb_tlds"])
    rts_y = np.array(exp5["vb_tlds_rts"])
    vb_w = np.array(exp5["vb_w"])

    # (a) 2D Face Center Trajectory (zoom on outlier frames 23 & 44)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(true_y[:, 0], true_y[:, 1], "k-", lw=2.0, label="真值轨迹", zorder=4)
    ax.scatter(raw_y[:, 0], raw_y[:, 1], s=14, color="#9aa5b1", alpha=0.8, label="RetinaFace 原始观测", zorder=2)
    ax.plot(kf_y[:, 0], kf_y[:, 1], "--", color=C_BLUE, lw=1.6, label="标准 KF (LDS)", zorder=3)
    ax.plot(vb_y[:, 0], vb_y[:, 1], "-", color=C_RED, lw=1.8, label="VB-tLDS (在线, ν=2)", zorder=5)
    # Highlight frames 23 and 44 with crisp arrows
    ann_cfg = [
        (22, (raw_y[22, 0] - 28, raw_y[22, 1] - 12), "f23 模糊野值"),
        (43, (raw_y[43, 0] + 10, raw_y[43, 1] + 10), "f44 模糊野值"),
    ]
    for fi, txt_xy, txt in ann_cfg:
        ax.scatter([raw_y[fi, 0]], [raw_y[fi, 1]], s=75, facecolors="none", edgecolors=C_ORANGE, lw=1.8, zorder=6)
        ax.annotate(txt, (raw_y[fi, 0], raw_y[fi, 1]), xytext=txt_xy,
                    arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.1),
                    fontsize=7.3, color=C_ORANGE, fontweight="bold")
    ax.set_xlabel("人脸框中心 x (px)")
    ax.set_ylabel("人脸框中心 y (px)")
    ax.set_title("(a) RK3568 实机 60 帧动态人脸中心轨迹")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)

    # (b) Framewise Euclidean localization error
    ax = fig.add_subplot(gs[0, 1])
    e_raw = np.hypot(raw_y[:, 0] - true_y[:, 0], raw_y[:, 1] - true_y[:, 1])
    e_kf = np.hypot(kf_y[:, 0] - true_y[:, 0], kf_y[:, 1] - true_y[:, 1])
    e_vb = np.hypot(vb_y[:, 0] - true_y[:, 0], vb_y[:, 1] - true_y[:, 1])
    e_rts = np.hypot(rts_y[:, 0] - true_y[:, 0], rts_y[:, 1] - true_y[:, 1])
    ax.plot(frames, e_raw, color="#b0b8c0", lw=1.1, ls=":", marker=".", ms=3.5, label=f"原始观测 (RMSE={np.sqrt(np.mean(e_raw**2)):.2f} px)")
    ax.plot(frames, e_kf, "--", color=C_BLUE, lw=1.6, label=f"标准 KF (RMSE={np.sqrt(np.mean(e_kf**2)):.2f} px)")
    ax.plot(frames, e_vb, "-", color=C_RED, lw=1.9, label=f"VB-tLDS 在线 (RMSE={np.sqrt(np.mean(e_vb**2)):.2f} px)")
    ax.plot(frames, e_rts, "-.", color=C_GREEN, lw=1.3, alpha=0.85, label=f"VB-tLDS-RTS 离线 (RMSE={np.sqrt(np.mean(e_rts**2)):.2f} px)")
    for fi in (22, 43):
        ax.axvspan(fi + 0.5, fi + 1.5, color=C_ORANGE, alpha=0.14)
    ax.set_xlabel("视频帧序号 t")
    ax.set_ylabel("中心定位误差 (px)")
    ax.set_title("(b) 逐帧定位误差与模糊野值/拖尾抑制")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.3)

    # (c) Online variational precision weight E[w_t] response (unclipped!)
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(frames, vb_w, "o-", color=C_PURPLE, lw=1.4, ms=3.2, label="观测精度权重 $E[\\omega_t]$")
    ax.axhline(1.0, color=C_GRAY, ls="--", lw=1.0, label="标准高斯 KF 恒定权重=1")
    for fi, xoff, yoff in [(22, -13.5, -0.04), (43, 2.0, -0.04)]:
        ax.scatter([fi + 1], [vb_w[fi]], color=C_RED, s=55, zorder=5)
        ax.annotate(f"f{fi+1}: {vb_w[fi]:.2f}\n(R×{1/vb_w[fi]:.1f})",
                    (fi + 1, vb_w[fi]), xytext=(fi + 1 + xoff, vb_w[fi] + yoff),
                    fontsize=7.3, color=C_RED, fontweight="bold")
    ax.set_xlabel("视频帧序号 t")
    ax.set_ylabel("后验观测精度权重 $E[\\omega_t]$")
    ax.set_title("(c) 变分推断在线自适应观测降权响应")
    ax.set_ylim(0.10, float(np.max(vb_w)) * 1.12)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    # (d) nu sensitivity + inset ELBO monotonicity (zero overlap!)
    ax = fig.add_subplot(gs[1, 1])
    ns = exp5["nu_sweep"]
    nus = [x["nu"] for x in ns]
    rmses = [x["pos_rmse"] for x in ns]
    f23s = [x["f23_err"] for x in ns]
    kf_rmse = np.sqrt(np.mean(e_kf ** 2))
    ax.semilogx(nus, rmses, "o-", color=C_RED, lw=1.9, ms=5.0, label="整体 RMSE (px)")
    ax.semilogx(nus, f23s, "s--", color=C_ORANGE, lw=1.6, ms=4.5, label="f23 野值峰值误差 (px)")
    ax.axhline(kf_rmse, color=C_BLUE, ls=":", lw=1.3, label=f"高斯极限 KF RMSE={kf_rmse:.2f} px")
    ax.set_xlabel("Student-t 自由度 ν（对数轴）")
    ax.set_ylabel("定位误差 (px)")
    ax.set_title("(d) 自由度 ν 敏感性（ν→∞ 收敛至高斯 KF）")
    ax.set_ylim(2.95, 8.2)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.4)

    # Inset placed cleanly in empty lower-right band above red curve
    ax_in = ax.inset_axes([0.55, 0.24, 0.41, 0.30])
    elbo23 = exp5["elbo_f23"][:8]
    ax_in.plot(np.arange(1, len(elbo23) + 1), elbo23, "o-", color=C_GREEN, lw=1.5, ms=3.2)
    ax_in.set_title("f23 变分 ELBO 单调收敛", fontsize=6.9)
    ax_in.set_xticks([1, 2, 4, 6, 8])
    ax_in.tick_params(labelsize=6.5)
    ax_in.grid(True, alpha=0.25)

    fig.savefig(os.path.join(FIG_DIR, "fig5_vb_tlds_tracking.png"), bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(FIG_DIR, exist_ok=True)
    with open(os.path.join(RES_DIR, "exp5_vb_tlds.json"), encoding="utf-8") as f:
        exp5 = json.load(f)
    plot_fig5(exp5)
    print("Generated fig5_vb_tlds_tracking.png")

    if os.path.exists(os.path.join(RES_DIR, "exp1_latent.json")):
        with open(os.path.join(RES_DIR, "exp1_latent.json"), encoding="utf-8") as f:
            exp1 = json.load(f)
        with open(os.path.join(RES_DIR, "exp2_degradation.json"), encoding="utf-8") as f:
            exp2 = json.load(f)
        with open(os.path.join(RES_DIR, "exp3_discriminative_calib.json"), encoding="utf-8") as f:
            exp3 = json.load(f)
        with open(os.path.join(RES_DIR, "exp4_reject_seq_ablation.json"), encoding="utf-8") as f:
            exp4 = json.load(f)
        art = np.load(os.path.join(RES_DIR, "exp_artifacts.npz"))
        plot_fig1(exp1, art)
        print("Generated fig1_latent_ard.png")
        plot_fig2(exp1, exp2, art)
        print("Generated fig2_gmm_degradation.png")
        plot_fig3(exp3, art)
        print("Generated fig3_roc_calibration.png")
        plot_fig4(exp4)
        print("Generated fig4_reject_seqes.png")


if __name__ == "__main__":
    main()
