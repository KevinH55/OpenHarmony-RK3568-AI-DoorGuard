# 第七部分：基于现代数字信号处理的统计检测与卡尔曼滤波优化

> 对应模块目录：[`algorithms/dsp_optimization/`](../algorithms/dsp_optimization/)  
> 在线服务集成：[`server_cpp/posthoc_engine.hpp`](../server_cpp/posthoc_engine.hpp) 与 [`server_cpp/face_server_v4.cpp`](../server_cpp/face_server_v4.cpp)

在完成 OpenHarmony 5.0 + RK3568 NPU 零拷贝端侧门禁原型（`docs/01`–`06`）后，我们在真实板端 LFW 1000 对基准与动态视频通行测试中发现了两类典型的随机信号处理瓶颈：

1. **单帧固定经验门限（$\eta=0.55$）拒识率过高**：未依据统计信号检测准则设计判决边界，在 RK3568 INT8 实测 1000 对 LFW 上拒识率（FRR）高达 **46.40%**（检测概率 $P_D$ 仅 **53.60%**）。
2. **逐帧独立检测缺乏时序约束**：行人走近门禁且伴随轻微运动模糊或光照抖动时，RetinaFace 原始检测框发生明显像素跳变，导致 112×112 识别 ROI 失稳。

本阶段引入《现代数字信号处理》理论，在不重训任何 NPU 权重的前提下，完成 **量化噪声机理建模、超球面匹配滤波与多帧奈曼-皮尔逊（NP）似然比检测、6 维状态空间卡尔曼滤波** 三项板端优化。

---

## 1. 两阶段随机信号处理模型与量化直流偏置机理

![DSP 信号处理与统计检测模型](../algorithms/dsp_optimization/figures/fig1_dsp_model.png)

### 1.1 8-bit 量化噪声与特征坍缩根因
将 8-bit 整型量化误差 $q(n)$ 建模为均匀分布 $U(-\Delta/2, \Delta/2)$ 的加性白噪声，其量化步长、噪声方差与量化信噪比（SQNR）为：

$$\Delta = \frac{x_{\max} - x_{\min}}{2^8 - 1}, \qquad \sigma_q^2 = \mathbb{E}[q^2(n)] = \frac{\Delta^2}{12}, \qquad \mathrm{SQNR} = 10\lg\frac{\sigma_x^2}{\sigma_q^2}$$

- **工程现象**：早期量化部署曾出现任意两张人脸余弦相似度均超过 `0.99` 的“特征坍缩”。
- **信号机理**：UINT8 图像存在约 `127.5` 的强正直流分量（DC Offset），经多层卷积累加后迫使 INT8 激活正饱和，交流辨别分量功率被淹没。
- **物理校正**：施加零均值归一化 $\tilde{I} = (I - 127.5)/128.0$ 消除直流偏置并将动态范围严格对齐至 $[-1, 1]$，恢复有效 SQNR 与特征超球面可分性。

---

## 2. 超球面匹配滤波与多帧 NP 似然比检测

### 2.1 数学等价性
注册模板 $\mathbf{g}_i$ 与探针特征 $\mathbf{f}_k$ 经 $L_2$ 归一化后均位于 512 维单位超球面。合法用户假设 $H_1$ 下观测满足 $\mathbf{f}_k = \alpha \mathbf{g}_i + \mathbf{w}_k$。在加性白噪声背景下，线性滤波器权向量取 $\mathbf{h} = \mathbf{g}_i$ 时输出相关统计量 $T_k = \mathbf{g}_i^\top \mathbf{f}_k$ 取得最大输出信噪比——即 **余弦相似度严格等价于单位超球面上的归一化匹配滤波器**。

### 2.2 RK3568 实测分布诊断与多帧 AR(1) 融合
在 RK3568 NPU 上运行 `dsp_board_eval.cpp` 实测全部 1000 对 LFW 样本（500 正 / 500 负，有效检出率 100%，原始日志见 [`lfw_scores_int8.csv`](../algorithms/dsp_optimization/data/lfw_scores_int8.csv)）：
- 冒充者假设 $H_0$：$\hat{\mu}_0 = 0.218,\ \hat{\sigma}_0 = 0.098$
- 合法用户假设 $H_1$：$\hat{\mu}_1 = 0.551,\ \hat{\sigma}_1 = 0.140$

可见经验门限 $\eta = 0.55$ 恰好落于 $H_1$ 均值处，必然导致近半合法用户被拒识。

门禁场景中入侵先验 $P(H_0)$ 未知且误放行代价极高，因此采用 **奈曼-皮尔逊（NP）准则**（严格约束虚警概率 $P_F \le \alpha$ 下最大化检测概率 $P_D$），并构造连续 $N$ 帧多采样似然比统计量 $\bar{T}_N = \frac{1}{N}\sum_{k=1}^N T_k$。计及连续视频帧间 AR(1) 相关性 $\rho \in [0, 1)$ 时，等效方差按如下闭式规律收缩：

$$\sigma_{\mathrm{eff}}^2(N, \rho) = \frac{\sigma^2}{N^2} \sum_{p=1}^{N}\sum_{q=1}^{N} \rho^{|p-q|}, \qquad \bar{T}_N \underset{H_0}{\overset{H_1}{\gtrless}} \eta_N$$

![RK3568 实测 LFW 分布与多帧经验 ROC](../algorithms/dsp_optimization/figures/fig2_detection_roc.png)

### 2.3 RK3568 实测统计检测对比（1000 对 LFW INT8）

| 检测方案配置 | 判决门限 $\eta$ | 误识率 FAR ($P_F$) | 真通过率 $P_D$ (TAR) | 拒识率 FRR | 准确率 Acc | 鉴权窗口 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 原固定经验单帧门限 ($N=1$) | `0.550` | `0.00%` | `53.60%` | `46.40%` | `76.80%` | `102.9 ms` |
| 单帧 NP 准则 ($\alpha=0.2\%$) | `0.466` | `0.20%` | `75.67%` | `24.33%` | `87.74%` | `102.9 ms` |
| 单帧贝叶斯最小错误率 | `0.372` | `6.20%` | `90.60%` | `9.40%` | `92.20%` | `102.9 ms` |
| **3 帧似然比 + NP ($\alpha=0.2\%$)** | **`0.376`** | **`0.20%`** | **`97.81%`** | **`2.19%`** | **`98.81%`** | **`308.6 ms`** |
| 3 帧似然比 + NP ($\alpha=0.1\%$) | `0.388` | `0.10%` | `97.08%` | `2.92%` | `98.49%` | `308.6 ms` |
| **5 帧似然比 + NP ($\alpha=0.1\%$)** | **`0.347`** | **`0.10%`** | **`99.81%`** | **`0.19%`** | **`99.86%`** | **`514.4 ms`** |

*注：在 $\alpha=0.2\%$ 下，5 帧 NP 融合的检测概率进一步达到 `99.88%`。*

---

## 3. 6 维状态空间卡尔曼滤波与实机动态验证

定义 6 维状态向量 $\mathbf{x}(k) = [c_x, c_y, w, h, v_x, v_y]^\top$，按帧周期 $\Delta t = 0.102\text{ s}$ 建立离散常速线性状态空间模型：

$$\mathbf{x}(k) = \mathbf{F}\mathbf{x}(k-1) + \mathbf{v}_1(k), \qquad \mathbf{y}(k) = \mathbf{H}\mathbf{x}(k) + \mathbf{v}_2(k)$$

每帧仅通过一步预测、新息 $\boldsymbol{\nu}(k) = \mathbf{y}(k) - \mathbf{H}\hat{\mathbf{x}}(k|k-1)$ 与 Riccati 协方差递归完成 LMMSE 最优估计；当瞬间遮挡导致漏检时，滤波器自动切入纯预测外推以维持 ROI 连续性。

![RK3568 60 帧实测卡尔曼滤波轨迹对比](../algorithms/dsp_optimization/figures/fig3_kalman_tracking.png)

### RK3568 Cortex-A55 实机 60 帧动态跟踪结果（[`kalman_board_track.csv`](../algorithms/dsp_optimization/data/kalman_board_track.csv)）
- **稳态中心定位 RMSE（第 3–60 帧）**：`5.95 px → 3.89 px`（**降低 `34.5%`**；全 60 帧统计为 `5.917 → 3.921 px`）
- **第 23 帧运动模糊峰值误差**：`17.69 px → 6.80 px`
- **人脸框宽/高抖动标准差**：分别降低 **`43.0%`** 与 **`46.1%`**
- **RK3568 Cortex-A55 实测耗时（10,000 次均值，[`kalman_cpu_timing.txt`](../algorithms/dsp_optimization/data/kalman_cpu_timing.txt)）**：**`2.04 μs/帧`**（占整帧推理周期 `< 0.002%`）

> **演进衔接**：标准高斯卡尔曼滤波在剧烈非高斯运动模糊野值（如第 23、44 帧）下仍存在一定响应拖尾；在下一阶段 [`docs/08_prml_heteroscedastic_vb_tlds.md`](08_prml_heteroscedastic_vb_tlds.md) 中，我们进一步引入基于 Student-$t$ 观测噪声的在线变分重尾线性动态系统（`VB-tLDS`），将定位 RMSE 进一步压低至 `3.221 px`、第 23 帧峰值再降 `50.4%`。
