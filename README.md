# OpenHarmony-RK3568-AI-DoorGuard

[English](#english) | [简体中文](#简体中文)

---

<a name="english"></a>

# English Version

An end-to-end, product-ready edge AI face recognition access control system on **OpenHarmony 5.0** and **Rockchip RK3568 NPU** (Cortex-A55, 1.0 TOPS), continuously evolved from a full-stack embedded prototype into a mathematically grounded **Statistical DSP & Post-Hoc Probabilistic ML (PRML)** edge inference platform.

---

## 🚀 Project Evolution (3 Milestones)

| Stage | Focus | Key Upgrades | Real RK3568 Hardware Gain |
| :--- | :--- | :--- | :--- |
| **V1.0 — Full-Stack Prototype** (`docs/01`–`06`) | Embedded OS, Drivers & Zero-Copy IPC | RKNPU driver porting, Glibc side-loading on Musl, UDS `SCM_RIGHTS` + `mmap` zero-copy IPC, RetinaFace + ResNet-18 ArcFace INT8, OpenHarmony daemon & ArkTS UI | End-to-end latency **`517.43 → 102.88 ms`** (`-80.1%`), IPC **`< 0.05 ms`**, `~9.8 FPS` |
| **V1.5 — Modern DSP Stage** (`docs/07`, [`algorithms/dsp_optimization/`](algorithms/dsp_optimization/)) | Statistical Signal Detection & State-Space Tracking | Zero-mean quantization DC-offset analysis, Hypersphere Matched Filter + AR(1)-aware Multi-Frame Neyman-Pearson (NP) LLR Detector, 6-D State-Space Kalman Filter | `PD@FAR≤0.2%`: `53.60% →` **`97.81%`** (3-frame NP) / **`99.81%`** (5-frame @ `FAR=0.1%`); 6-D KF **`2.04 μs/frame`**, center RMSE **`-34.5%`** |
| **V2.0 — PRML Probabilistic Stage** (`docs/08`, [`algorithms/prml_probabilistic/`](algorithms/prml_probabilistic/), [`face_server_v4.cpp`](server_cpp/face_server_v4.cpp)) | Zero-Retraining 3-Layer Post-Hoc Bayesian Inference | **`ARD-HST-PLDA`** (PX-EM + unnormalized norm heteroscedasticity + ARD pruning), **`UP-BLR`** (dual-uncertainty Laplace-Probit + closed-form asymmetric ternary reject), **`UW-SeqES`** (quality-gated early stopping), **`VB-tLDS`** (online variational heavy-tailed Student-t tracker) | 10-fold LFW INT8 (6,000 pairs): **`AUC 0.9582 → 0.9914`**, **`EER 10.65% → 4.00% (-62.4%)`**, **`TAR@0.1% 54.90% → 81.63% (+26.73 pp)`**, **`5.28×`** gallery compression (`388 B/ID`), `VB-tLDS` RMSE **`3.221 px`** (f23 blur spike **`-50.4%`**), total C++ overhead **`147.5 μs/frame`** (**`0.35%`** of INT8 cycle) |

---

## 🌟 Key Technical Features

- **Zero-Copy IPC Architecture**: Decoupled the Glibc C++ inference daemon from the Musl ArkTS client via **Unix Domain Socket (UDS)** + **`SCM_RIGHTS`** FD passing + **`mmap`** shared memory (IPC latency `< 0.05 ms`).
- **Glibc Side-Loading on Musl**: Isolated vendor closed-source `librknnrt.so` (Glibc ABI) on OpenHarmony's native Musl environment via explicit `ld-linux-aarch64.so.1` bootstrapping.
- **Stage 1 — Statistical Signal Processing & Kalman Tracking**:
  - Proven equivalence between L2-normalized cosine scoring and hypersphere matched filtering; AR(1)-aware multi-frame NP LLR fusion (`N=3`, `eta=0.376`) eliminates the `46.40%` FRR of the legacy fixed `0.55` threshold.
  - 6-D constant-velocity Kalman Filter stabilizes RetinaFace crops at `2.04 μs/frame` on Cortex-A55.
- **Stage 2 — Post-Hoc PRML Probabilistic Verification & Heavy-Tailed Tracking**:
  - **`ARD-HST-PLDA`**: Reuses pre-normalization embedding L2 norm `q_n` as a zero-cost quality proxy (`Spearman = +0.5631` with positive similarity) to model heteroscedastic quantization noise, prunes `512 → M* ≈ 97` (`5.28×` compression), and closes the INT8-vs-FP16 accuracy gap (`0.9896` vs `0.9892`).
  - **`UP-BLR` + `UW-SeqES`**: Combines epistemic parameter variance and aleatoric sample variance into a Probit posterior (`NLL -55.2%`), derives closed-form asymmetric ternary reject thresholds (`ACCEPT / REJECT / RECAPTURE`, Bayes risk `-42%–53%`), and supports quality-gated 5-frame early stopping.
  - **`VB-tLDS`**: Online Student-t (`nu=2`) variational Kalman filter automatically down-weights sudden motion-blur outliers (`E[w_t] = 0.3185` on blur frame 23) at `6.05 μs/frame` on Cortex-A55.
- **Unified C++ Service (`server_cpp/face_server_v4.cpp` + `posthoc_engine.hpp`)**: Integrates both `VB-tLDS` / `Kalman6D` tracking and `Multi-Frame NP` / `ARD-HST-PLDA + UP-BLR` verification directly into the zero-copy UDS daemon while maintaining backward-compatible JSON output.

---

## 📐 System Architecture

```text
+-----------------------------------------------------------------------+
|               OpenHarmony Native Environment (ArkTS)                  |
|    [ ArkUI Stack UI ]  <-->  [ CameraKit UVC ]  <-->  [ NAPI C++ ]    |
+-----------------------------------+-----------------------------------+
                                    | UDS Control + SCM_RIGHTS FD (mmap)
                                    v
+-----------------------------------------------------------------------+
|             Heterogeneous Glibc Inference Daemon (C++ v4)             |
|  RetinaFace INT8  -->  [ VB-tLDS (nu=2) / 6-D Kalman ROI Tracker ]    |
|                              | (Stabilized 112x112 Crop)              |
|                              v                                        |
|  ResNet-18 INT8   -->  Raw 512-D Embedding + Quality Norm q_n         |
|                              |                                        |
|                              v                                        |
|  [ Post-Hoc Engine (< 0.15 ms on Cortex-A55) ]                        |
|   • Stage 1: Hypersphere Matched Filter + Multi-Frame NP LLR (N=3)    |
|   • Stage 2: ARD-HST-PLDA (512->97) + UP-BLR Ternary Reject/SeqES     |
+-----------------------------------+-----------------------------------+
                                    | DRM (/dev/dri/renderD129)
                                    v
+-----------------------------------------------------------------------+
|          Linux 5.10 Kernel (RKNPU v0.9.8) & RK3568 1.0 TOPS NPU       |
+-----------------------------------------------------------------------+
```

---

## 📁 Repository Structure

```text
.
├── algorithms/
│   ├── dsp_optimization/             # Stage 1: Modern DSP (C++ board eval, real CSVs, Python, Figs 1-3)
│   └── prml_probabilistic/           # Stage 2: PRML (ARD-HST-PLDA, UP-BLR, UW-SeqES, VB-tLDS, C++ bench, JSON, Figs 0-5)
├── client_app/                       # OpenHarmony ArkTS Application (DevEco Studio + NAPI UDS bridge)
├── docs/
│   ├── 01_npu_driver_移植.md          # Linux 5.10 RKNPU kernel driver porting
│   ├── 02_display_touch_适配.md       # Display & touchscreen HDF/kernel adaptation
│   ├── 03_glibc_env_搭建.md           # Glibc side-loading container on OpenHarmony Musl
│   ├── 04_model_pipeline_优化.md      # RetinaFace + MobileFaceNet/ResNet-18 RKNN quantization
│   ├── 05_app_server_实现.md          # Zero-copy UDS+mmap daemon & ArkTS client implementation
│   ├── 06_performance_testing.md     # Baseline system latency & LFW benchmark
│   ├── 07_dsp_signal_detection_kalman.md   # Stage 1: DSP statistical detection & 6-D Kalman report
│   └── 08_prml_heteroscedastic_vb_tlds.md  # Stage 2: Post-hoc PRML & VB-tLDS report
├── driver_patch/                     # Overlay patches mirroring OpenHarmony source tree
├── glibc_libs/                       # Side-loading Glibc runtime & RKNN Runtime v1.4.0 headers/libs
├── server_cpp/
│   ├── posthoc_engine.hpp            # Reusable header: Kalman6D, VB-tLDS, Multi-Frame NP, ARD-HST-PLDA + UP-BLR
│   ├── face_server_v4.cpp            # Upgraded zero-copy UDS service with DSP & PRML post-hoc engine
│   ├── face_server_v3.cpp            # Baseline zero-copy UDS service
│   ├── face_server_v2.cpp            # Legacy TCP/UDS service
│   └── build.sh                      # Unified cross-compile script (./build.sh [v2|v3|v4|all])
├── tools/                            # ONNX/RKNN conversion scripts & local test client
└── README.md
```

---

## 📊 Real RK3568 Hardware Benchmarks

### 1. System Latency & Edge Post-Hoc Overhead
| Component | Platform | Latency | Notes |
| :--- | :--- | :---: | :--- |
| Full Pipeline (`TCP + FP32`, Base) | RK3568 | `517.43 ms` | Baseline before UDS & INT8 |
| Full Pipeline (`UDS + INT8`, 640×480) | RK3568 | **`102.88 ms`** | `~9.8 FPS` (IPC `< 0.05 ms`) |
| Single Face Crop Cycle (LFW 250×250, INT8) | RK3568 NPU | **`41.03 ms`** | `dec 2.79 + det 22.38 + rec_int8 15.85 ms` (`3.36×` faster than FP16) |
| Stage 1: 6-D Kalman Filter | Cortex-A55 C++ | **`2.04 μs`** | `10,000`-run average |
| Stage 2: Full 1:1 PRML Post-Hoc (`M*=96`) | Cortex-A55 C++ | **`147.5 μs`** | Proj `134.71` + LLR `6.68` + UP-BLR `0.07` + VB-tLDS `6.05 μs` (**`0.35%`** of 41.03 ms) |

### 2. Verification Accuracy & Tracking Progression (Physical RK3568 NPU Data)
| Stage & Method | Dataset (RK3568 INT8) | AUC | EER / FRR | TAR@FAR=0.1% / PD | Gallery / Tracking Gain |
| :--- | :--- | :---: | :---: | :---: | :--- |
| V1.0 Fixed Cosine (`eta=0.55`) | 1,000 pairs LFW | — | `FRR 46.40%` | `PD 53.60%` | `2048 B/ID`, raw RMSE `5.917 px` |
| V1.5 DSP 3-Frame NP + 6-D KF | 1,000 pairs + 60F track | — | `FRR 2.19%` | `PD 97.81% (@0.2%)` | Steady RMSE `3.89 px` (`-34.5%`) |
| V2.0 Baseline 512D Cosine | 6,000 pairs (10-fold) | `0.9582` | `EER 10.65%` | `TAR 54.90%` | `2048 B/ID`, `NLL 0.2564` |
| V2.0 **`ARD-HST-PLDA`** (`M*≈97`) | 6,000 pairs (10-fold) | `0.9896` | `EER 5.00%` | `TAR 76.10%` | **`388 B/ID` (`5.28×` compression)** |
| V2.0 **`ARD-HST-PLDA + UP-BLR + VB-tLDS`** | 6,000 pairs + 60F track | **`0.9914`** | **`EER 4.00%`** | **`TAR 81.63%`** | **`NLL 0.1149 (-55.2%)`**, RMSE **`3.221 px`** (f23 **`-50.4%`**) |

---

## 📜 License
This project is licensed under the Apache License 2.0.

---

<a name="简体中文"></a>

# 简体中文版

基于 **OpenHarmony 5.0** 与 **瑞芯微 RK3568 NPU**（Cortex-A55, 1.0 TOPS）开发的端侧 AI 人脸识别门禁系统。本项目已从最初的嵌入式全栈零拷贝原型（V1.0），持续演进为融合 **现代数字信号处理（V1.5）** 与 **后置概率机器学习 PRML 框架（V2.0）** 的完整软硬协同研究与工程平台。

---

## 🚀 项目三阶段演进总览

| 阶段 | 核心主题 | 关键技术升级 | RK3568 实机收益 |
| :--- | :--- | :--- | :--- |
| **V1.0 — 全栈嵌入式原型**<br>(`docs/01`–`06`) | 驱动移植、Glibc 旁路与零拷贝架构 | Linux 5.10 RKNPU 驱动适配、Musl 下显式 Glibc 沙箱、UDS `SCM_RIGHTS` + `mmap` 零拷贝、RetinaFace + ResNet-18 INT8、系统守护进程与 ArkTS 客户端 | 端到端时延 **`517.43 → 102.88 ms`**（降 **`80.1%`**），IPC **`< 0.05 ms`**，吞吐 `~9.8 FPS` |
| **V1.5 — 现代数字信号处理优化**<br>([`docs/07`](docs/07_dsp_signal_detection_kalman.md), [`dsp_optimization/`](algorithms/dsp_optimization/)) | 统计信号检测与状态空间滤波 | 量化直流偏置机理校正、超球面匹配滤波 + 计及 AR(1) 相关的多帧奈曼-皮尔逊（NP）似然比融合、6 维状态空间卡尔曼滤波器 | `FAR≤0.2%` 下检测概率 $P_D$：`53.60% →` **`97.81%`**（3 帧）/ **`99.81%`**（5 帧@`0.1%`）；板端 KF **`2.04 μs/帧`**，中心定位 RMSE 降 **`34.5%`** |
| **V2.0 — 机器学习 PRML 后置概率框架**<br>([`docs/08`](docs/08_prml_heteroscedastic_vb_tlds.md), [`prml_probabilistic/`](algorithms/prml_probabilistic/), [`face_server_v4.cpp`](server_cpp/face_server_v4.cpp)) | 零重训三层概率推理、双源校准与重尾跟踪 | **`ARD-HST-PLDA`**（PX-EM + 未归一化模长异方差 + ARD 自动定维）、**`UP-BLR`**（双源不确定性 Probit 校准 + 非对称闭式三元拒识）、**`UW-SeqES`**（质量门控序贯早停）、**`VB-tLDS`**（在线变分重尾 Student-$t$ 轨迹跟踪） | 10 折 LFW View-2（6,000 对 INT8）：**`AUC 0.9582 → 0.9914`**、**`EER 10.65% → 4.00% (-62.4%)`**、**`TAR@0.1% 54.90% → 81.63% (+26.73 pp)`**、底库压缩 **`5.28×`**（`388 B/人`）、`VB-tLDS` RMSE **`3.221 px`**（f23 模糊峰值再降 **`50.4%`**），全后置 C++ 开销仅 **`147.5 μs/帧`**（占帧周期 **`0.35%`**） |

---

## 🛠️ 编译与复现指南

### 1. 交叉编译升级版 C++ 推理服务端 (`server_cpp/`)
`server_cpp/build.sh` 已修复旧版路径拼写问题并支持一键编译 `v2 / v3 / v4 / all`：
```bash
cd server_cpp
chmod +x build.sh
./build.sh v4     # 默认生成 face_server（集成 VB-tLDS / 6D-KF + 多帧 NP + 可选 PRML 后置引擎）
./build.sh all    # 同时编译 v2 / v3 / v4
```

部署至 RK3568 开发板运行（支持命令行切换跟踪器与决策模式）：
```bash
hdc file send server_cpp/face_server /data/rknn_env/
hdc shell "chmod +x /data/rknn_env/face_server"
# 默认启动：VB-tLDS 重尾跟踪 + 3 帧 NP 统计判决（无需额外权重文件）
hdc shell "cd /data/rknn_env && ./run_glibc.sh ./face_server --tracker vbtlds --mode dsp_np --np-frames 3 --np-eta 0.376"
# 若已导出拟合好的 PRML 紧凑权重 prml_model.bin，可直接开启完整三层概率推理：
hdc shell "cd /data/rknn_env && ./run_glibc.sh ./face_server --tracker vbtlds --mode prml --prml-model /data/rknn_env/prml_model.bin"
```

### 2. 复现 Stage 1（《现代数字信号处理》实验与图表）
```bash
# 无需连板即可直接基于实机 CSV 日志复算全部指标并重绘图 1–3
cd algorithms/dsp_optimization/python
python3 analyze_board_data.py
python3 plot_fig1_dsp.py
python3 plot_real_board_figures.py

# 交叉编译板端实测程序 dsp_board_eval
cd ../cpp && chmod +x build.sh && ./build.sh
```

### 3. 复现 Stage 2（《机器智能与数据科学》实验与图表）
```bash
# 无需连板即可直接运行实验 5（VB-tLDS 60 帧实机轨迹复现）与三层架构图生成
cd algorithms/prml_probabilistic/python
pip install -r requirements.txt
python3 run_exp5_tracking.py
python3 plot_architecture.py

# 交叉编译板端特征批量导出与微秒级 C++ 评测工具（prml_feat_dump / prml_infer_bench）
cd ../cpp && chmod +x build.sh && ./build.sh
```

---

## 📚 完整技术文档索引

- [`docs/01_npu_driver_移植.md`](docs/01_npu_driver_移植.md) — Linux 5.10 RKNPU 内核驱动移植
- [`docs/02_display_touch_适配.md`](docs/02_display_touch_适配.md) — 屏幕与触摸屏 HDF/内核适配
- [`docs/03_glibc_env_搭建.md`](docs/03_glibc_env_搭建.md) — OpenHarmony Musl 环境 Glibc 旁路容器构建
- [`docs/04_model_pipeline_优化.md`](docs/04_model_pipeline_优化.md) — RetinaFace 与识别模型 RKNN 量化管线
- [`docs/05_app_server_实现.md`](docs/05_app_server_实现.md) — UDS 零拷贝服务端与 ArkTS 客户端实现
- [`docs/06_performance_testing.md`](docs/06_performance_testing.md) — 基线系统端到端时延与 LFW 评测
- [`docs/07_dsp_signal_detection_kalman.md`](docs/07_dsp_signal_detection_kalman.md) — **Stage 1：现代数字信号处理（量化建模、超球面匹配滤波、多帧 NP 与 6 维卡尔曼滤波）**
- [`docs/08_prml_heteroscedastic_vb_tlds.md`](docs/08_prml_heteroscedastic_vb_tlds.md) — **Stage 2：PRML 后置概率框架（ARD-HST-PLDA、UP-BLR 双源校准与三元拒识、VB-tLDS 与 Cortex-A55 C++ 实机闭环）**

---

## 📜 许可证

本项目遵循 [Apache License 2.0](LICENSE) 开源协议。
