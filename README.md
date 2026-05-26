# OpenHarmony-RK3568-AI-DoorGuard

[English](#english) | [简体中文](#简体中文)

---

<a name="english"></a>

# English Version

An immersive, product-ready edge AI face recognition access control system based on OpenHarmony 5.0 and Rockchip RK3568 NPU (Cortex-A55, 1.0 TOPS).

This project implements a complete, full-stack embedded AI pipeline—ranging from Linux kernel driver porting, Glibc-Musl cross-environment compatibility, to high-performance C++ inference services and immersive ArkTS client interfaces.

---

## 🌟 Key Technical Features

- **Asynchronous Heterogeneous Architecture**: Decoupled the high-overhead AI inference engine (C++) from the UI interaction (ArkTS) via a local TCP Socket (127.0.0.1:8888). This guarantees 60fps UI rendering even during heavy AI workloads.
- **Glibc Side-loading on Musl Libc**: Solved the binary compatibility barrier (ABI Conflict) between OpenHarmony's native Musl libc and the vendor's closed-source Glibc-based NPU SDK (`librknnrt.so`). Implemented a lightweight isolated execution container via an explicit Glibc dynamic linker loader (`ld-linux`).
- **High-Performance Cascaded AI Pipeline**: Implemented a two-stage pipeline consisting of **RetinaFace** (face detection) and **ResNet-18** (face recognition/ArcFace) directly running on the RK3568 NPU. 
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
│   └── FaceRecAp/          # Main application project
├── docs/                   # Step-by-step technical implementation docs (01-06)
├── driver_patch/           # Overlay-based OpenHarmony patch files (mirroring source tree)
│   ├── device/             # init.rk3568.cfg daemon config
│   ├── drivers/            # HDF input service & compiling configs (BUILD.gn, input_service.map)
│   ├── kernel/             # Linux 5.10 kernel touchscreen driver (goodix.c)
│   └── vendor/             # Touch HCS platform & HDF device configs (input_config.hcs, device_info.hcs)
├── glibc_libs/             # Pre-configured side-loading Glibc environment & RKNPU Runtime v1.4.0
├── server_cpp/             # C++ AI Inference Service (TCP Server)
│   ├── build.sh            # One-click relative-path cross-compilation script
│   ├── face_server_v2.cpp  # Main inference service logic
│   └── stb_image*.h        # Lightweight header-only image processing libraries
├── tools/                  # Preprocessing, conversion, and local python test client
├── .gitignore              # Multi-language build-cache filtering configuration
└── README.md               # Project guide and architecture entry
```

---

## 🛠️ Compilation & Deployment

### 1. Apply System Patches (OpenHarmony Code Tree)
Since the `driver_patch/` directory mirrors the exact directory structure of the OpenHarmony source tree, you can merge and apply all configurations, device trees, and code patches with a single command:
```bash
# Execute at the root directory of your OpenHarmony source tree
cp -r /path/to/your/cloned/repo/driver_patch/* ./
```

### 2. Compile C++ Server (WSL / PC)
Inside the `server_cpp/` directory, a pre-configured `build.sh` script has been provided. It compiles the server using relative paths pointing to the integrated `glibc_libs` environment, avoiding any hardcoded directories:
```bash
cd server_cpp
# Give execution permission and run the script
chmod +x build.sh
./build.sh
```

### 3. Deploy to Board
Push the compiled binary and configuration to the writable directory of the board:
```bash
# Push binary to the board
hdc file send face_server /data/rknn_env/

# Set executive permissions and execute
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
- **Glibc 旁路加载机制（Side-loading）**：解决了 OpenHarmony 原生 Musl libc 与厂商闭源 AI 运行时库（Glibc 编译）之间的二进制接口冲突（ABI Conflict）。通过显式调用 Glibc 动态链接器（`ld-linux`）构建了安全的隔离执行容器。
- **级联式两阶段推理流水线**：在 NPU 上成功使能并级联运行了 **RetinaFace**（人脸检测）与 **ResNet-18**（特征提取/ArcFace）双算法。
- **L2 特征归一化与 1:N 检索**：在 C++ 服务端利用内存底库将提取的 512 维特征向量执行 L2 归一化处理，投影至单位超球面上。这一设计将复杂的余弦相似度计算简化为极速的向量点积运算（检索耗时 <0.1ms）。
- **系统级守护进程（Daemon）自愈集成**：将 C++ 推理服务注册为系统级守护进程 `face_server_daemon`（修改 `init.rk3568.cfg`），实现开机自启、错峰启动以及进程崩溃后的毫秒级自动拉起。
- **沉浸式 UI 与生命周期优化**：采用 ArkUI 的 `Stack` 层叠布局设计了沉浸式门禁界面，保持底层 `XComponent` 硬件长连接，彻底规避了相机频繁开关导致的内存生命周期冲突。

---

## 🛠️ 编译与部署流程

### 1. 应用系统补丁 (OpenHarmony 源码根目录)
由于本仓库的 `driver_patch/` 目录完美映射了 OpenHarmony 源码树的层级结构，您可以在 OpenHarmony 源码根目录下运行单条命令，一键完成所有内核、HDF、HCS 以及系统初始化脚本的合并与替换：
```bash
# 请在您本地的 OpenHarmony 源码树根目录下执行
cp -r /path/to/your/cloned/repo/driver_patch/* ./
```

### 2. 交叉编译 C++ 服务端 (PC端)
在 `server_cpp/` 目录下，本项目已配置好自适应相对路径的 `build.sh` 脚本。它会自动寻找本地交叉编译器并链接内置好的 `glibc_libs` 环境进行编译，无需手动配置繁琐的绝对路径：
```bash
cd server_cpp
# 赋予执行权限并编译
chmod +x build.sh
./build.sh
```

### 3. 部署至开发板 (板端)
通过 hdc 工具将编译产物分发至板端沙箱分区：
```bash
# 推送至板端可写分区
hdc file send face_server /data/rknn_env/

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
```
