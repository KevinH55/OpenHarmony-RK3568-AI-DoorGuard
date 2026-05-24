# OpenHarmony-RK3568-AI-DoorGuard

[English](#english) | [简体中文](#简体中文)

---

<a name="english"></a>

# English Version

An immersive, product-ready edge AI face recognition access control system based on OpenHarmony 5.0 and Rockchip RK3568 NPU (Cortex-A55, 1.0 TOPS).

This project implements a complete, full-stack embedded AI pipeline—ranging from Linux kernel driver porting, Glibc-Musl cross-environment compatibility, to high-performance C++ inference services and immersive ArkTS client interfaces.

---

## 🌟 Key Technical Breakthroughs & Features

- **Asynchronous Heterogeneous Architecture**: Decoupled the high-overhead AI inference engine (C++) from the UI interaction (ArkTS) via a local TCP Socket (127.0.0.1:8888). This guarantees 60fps UI rendering even during heavy AI workloads.
- **Glibc Side-loading on Musl Libc**: Solved the binary compatibility barrier (ABI Conflict) between OpenHarmony's native Musl libc and the vendor's closed-source Glibc-based NPU SDK (`librknnrt.so`). Implemented a lightweight isolated execution container via an explicit Glibc dynamic linker loader (`ld-linux`).
- **High-Performance Cascaded AI Pipeline**: Implemented a two-stage pipeline consisting of **RetinaFace** (face detection) and **ResNet-18** (face recognition/ArcFace) directly running on the RK3568 NPU. 
- **L2 Normalization & 1:N Retrieval**: Developed an in-memory database using C++ `std::map`. Implemented L2 Normalization on 512-D embeddings to project features onto a unit hypersphere, simplifying Cosine Similarity into ultra-fast dot product operations (<0.1ms).
- **System-level Daemon Integration**: Registered the C++ AI service as an autostart system daemon (`face_server_daemon`) under OpenHarmony's `init` process, providing automatic crash-recovery (Keep-Alive) and staggered boot timing.
- **Immersive UI & Lifecycle Optimization**: Built an ArkTS client using `Stack` layout, keeping the `XComponent` camera preview alive permanently to avoid hardware re-initialization crashes.

---

## 📐 System Architecture

```text
+---------------------------------------------------------+
|          OpenHarmony Native Environment (ArkTS)          |
|  +----------------+  +-----------------+  +----------+  |
|  |   ArkUI App    |  | CameraKit (UVC) |  |  Socket  |  |
|  +----------------+  +-----------------+  +----------+  |
+---------------------------+-----------------------------+
                            | (Binary TCP: 4-Byte Header + JPG)
                            v
+---------------------------------------------------------+
|           Heterogeneous Glibc Container (C++)           |
|  +----------------+  +-----------------+  +----------+  |
|  | Socket Service |  | AI Pipeline     |  | RKNN RT  |  |
|  |  (stb_image)   |  | (RetinaFace/Res)|  | (v1.4.0) |  |
|  +----------------+  +-----------------+  +----------+  |
+---------------------------+-----------------------------+
                            | (DRM / dev/dri/renderD129)
                            v
+---------------------------------------------------------+
|             Linux Kernel & Hardware Layer               |
|      +-------------------------+  +----------------+    |
|      | RKNPU Kernel v0.9.8     |  | RK3568 NPU HW  |    |
|      +-------------------------+  +----------------+    |
+---------------------------------------------------------+
```

---

## 📁 Repository Structure

```text
.
├── client_app/             # OpenHarmony ArkTS Application (DevEco Studio)
│   └── entry/              # Main App entry (rawfiles, sources)
├── server_cpp/             # C++ AI Inference Service (Injected Environment)
│   ├── face_server_v2.cpp  # Main service logic (TCP Server, AI Pipeline)
│   ├── stb_image.h         # Lightweight image decoder
│   └── run_glibc.sh        # Side-loading loader script
├── tools/                  # Model preprocessing and conversion tools
│   ├── fix_onnx_shape.py   # Fixed static Batch Size to 1
│   └── downgrade_onnx.py   # Downgraded ONNX IR version (10 -> 7)
├── driver_patch/           # RK3568 NPU kernel driver patches & config
│   ├── rk3568-mipi-atom.dtsi
│   └── init.rk3568.cfg     # System service daemon configuration
└── README.md
```

---

## 🛠️ Compilation & Deployment

### 1. Compile C++ Server (WSL / PC)
Use the Linaro `aarch64-linux-gnu` toolchain to compile with `-O3` optimization:
```bash
aarch64-linux-gnu-g++ face_server_v2.cpp -O3 \
  -I ./glibc_libs \
  -L ./glibc_libs \
  -lrknnrt -lstdc++ -lm \
  -o face_server
```

### 2. Deploy to AtomPi-CA1 (RK3568)
Push the compiled binary and configuration to the board:
```bash
# Push binary and libraries to writable partition
hdc file send face_server /data/rknn_env/
hdc file send init.rk3568.cfg /vendor/etc/

# Set executive permissions
hdc shell "chmod -R 777 /data/rknn_env/"
hdc shell reboot
```

---

## 📊 Performance Benchmark

Evaluated on 1,000 face pairs from the standard **LFW (Labeled Faces in the Wild)** dataset:

| Model Precision | Model Size | NPU Latency | Accuracy (Acc) | False Acceptance (FAR) | False Rejection (FRR) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP16 (Deployed)** | ~ 22 MB | ~ 96 ms | **89.5%** | **0.4%** | **20.6%** |
| **INT8 (Quantized)** | ~ 11 MB | ~ 41 ms | 88.6% | 0.2% | 22.6% |

- *Amdahl's Law Trade-off*: While INT8 quantization speeds up NPU execution, we deployed the **FP16** model in production to ensure absolute security (FAR close to 0%), as CPU-based pre-processing is the system's actual bottleneck.

---
## 📜 License
This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

---
<a name="简体中文"></a>

# 简体中文版

基于 OpenHarmony 5.0 与瑞芯微 RK3568 NPU（Cortex-A55, 1.0 TOPS 算力）开发的沉浸式、产品级端侧 AI 人脸识别门禁考勤系统。

本课题实现了完整的嵌入式 AI 全栈研发流程——涵盖 Linux 内核驱动移植、Glibc-Musl 运行环境兼容、高性能 C++ 推理服务构建以及 ArkTS 声明式客户端界面开发。

---

## 🌟 核心技术突破与特性

- **异步异构计算架构**：利用本地 TCP Socket（127.0.0.1:8888）将高负载的 C++ AI 推理引擎与上层的 ArkTS UI 界面进行进程级解耦，确保系统在 NPU 满载推理时仍能维持 60fps 的流畅交互。
- **Glibc 旁路加载机制（Side-loading）**：解决了 OpenHarmony 原生 Musl libc 与厂商闭源 AI 运行时库（Glibc编译）之间的二进制接口冲突（ABI Conflict）。通过显式调用 Glibc 动态链接器（`ld-linux`）构建了安全的隔离执行容器。
- **级联式两阶段推理流水线**：在 NPU 上成功使能并级联运行了 **RetinaFace**（人脸检测）与 **ResNet-18**（特征提取/ArcFace）双算法。
- **L2 特征归一化与 1:N 检索**：在服务端基于 C++ `std::map` 构建了内存底库，对提取的 512 维特征向量执行 L2 归一化处理将其投影至单位超球面上。这一设计将复杂的余弦相似度计算简化为极速的向量点积运算（检索耗时 <0.1ms）。
- **系统级守护进程（Daemon）自愈集成**：将 C++ 推理服务注册为系统级守护进程 `face_server_daemon`（修改 `init.rk3568.cfg`）。设置 `once: 0` 托管策略，实现了开机自启、错峰启动以及进程崩溃后的毫秒级自愈。
- **沉浸式 UI 与生命周期优化**：采用 ArkUI 的 `Stack` 层叠布局设计了沉浸式门禁界面。保持底层 `XComponent` 硬件长连接，彻底规避了相机频繁开关导致的内存生命周期冲突（Internal Slot 错误）。

---

## 🛠️ 编译与部署流程

### 1. 交叉编译 C++ 服务端 (PC端)
使用 Linaro 编译器，开启 `-O3` 极致优化进行编译：
```bash
aarch64-linux-gnu-g++ face_server_v2.cpp -O3 \
  -I ./glibc_libs \
  -L ./glibc_libs \
  -lrknnrt -lstdc++ -lm \
  -o face_server
```

### 2. 部署至开发板 (板端)
通过 hdc 工具将编译产物与配置文件分发至板端：
```bash
# 推送至可写分区与系统配置路径
hdc file send face_server /data/rknn_env/
hdc file send init.rk3568.cfg /vendor/etc/

# 赋予执行权限并重启
hdc shell "chmod -R 777 /data/rknn_env/"
hdc shell reboot
```

---

## 📊 算法性能评估 (LFW 数据集实测)

本课题在标准的 **LFW (Labeled Faces in the Wild)** 数据集（包含 500 对正样本，500 对负样本，共计 1000 组测试点）上进行了严谨的纯算法量化评估：

| 模型精度 | 模型文件体积 | NPU 推理时延 | 识别准确度 (Acc) | 误识率 (FAR) | 拒识率 (FRR) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **FP16 (最终部署)** | ~ 22 MB | ~ 96 ms | **89.5%** | **0.4%** | **20.6%** |
| **INT8 (对比量化)** | ~ 11 MB | ~ 41 ms | 88.6% | 0.2% | 22.6% |

- *阿姆达尔定律（Amdahl's Law）权衡*：虽然 INT8 量化能让 NPU 运行速度加倍，但会带来特征向量的精度漂移（拒识率上升）。由于系统整体瓶颈在于 CPU 侧的图像缩放预处理（约 410ms），NPU 加速对全局时延影响不明显。因此，系统最终部署版本**选择保留 FP16 原模型**，死守安防级别极低的 FAR（误识率），确保门禁安全。

---

## 📜 许可证

本项目遵循 [Apache License 2.0](LICENSE) 开源协议。
