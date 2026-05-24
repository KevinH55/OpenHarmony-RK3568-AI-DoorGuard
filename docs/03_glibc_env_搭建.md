`docs/03_glibc_env_搭建.md`
> **作用**：详细记录如何在 musl 标准系统下利用 side-loading 技术旁路加载动态链接器，从而直接运行 Glibc 的 NPU 推理服务。

```markdown
# 第三部分：Musl 环境下的 Glibc 旁路加载 (Side-loading) 微环境搭建

OpenHarmony 5.0 的用户空间全面采用轻量化的 **Musl Libc** 作为其 C 运行库。然而，瑞芯微（Rockchip）官方提供的 NPU 高性能运行时库 `librknnrt.so` 为闭源动态库，编译时强依赖 **Glibc**。

为了解决这一不兼容矛盾，本项目采用 **旁路加载（Side-loading）** 机制，在 OpenHarmony 系统的可写分区下构建出微型的隔离 Glibc 运行容器。

## 1. 准备微环境动态库

### 1.1 从交叉编译工具链中提取库
在 PC 开发机上，从 `aarch64-linux-gnu` 工具链中提取依赖动态库，并将版本锁定为能兼容底层内核 NPU v0.9.8 的唯一黄金组合版本：**RKNPU Runtime v1.4.0**：

```text
~/AI_Workspace/glibc_libs/
├── ld-linux-aarch64.so.1    # [关键] Glibc 动态加载器
├── libc.so.6                # Glibc 核心动态库
├── libm.so.6                # 数学函数库
├── libstdc++.so.6           # C++ 标准库
└── librknnrt.so             # [重要] 瑞芯微 NPU v1.4.0 运行时库
```

---

## 2. 部署微环境并配置重定向脚本

使用 `hdc` 工具将 PC 端打包好的库推送到开发板的可写沙箱分区：
```bash
# 在 PC 终端运行
hdc shell mkdir -p /data/rknn_env
hdc file send glibc_libs/ /data/rknn_env/
```

在板端 `/data/rknn_env` 目录下编写重定向引导脚本 `run_glibc.sh`：
```bash
#!/bin/sh
# 强制让动态链接器优先检索我们准备的 Glibc 沙箱目录，而不是系统默认的 Musl 目录
export LD_LIBRARY_PATH=/data/rknn_env/glibc_libs:$LD_LIBRARY_PATH

# 显式调度 Glibc 加载器来运行编译好的可执行程序
exec /data/rknn_env/glibc_libs/ld-linux-aarch64.so.1 "$@"
```
赋予脚本可执行权限：
```bash
chmod +x /data/rknn_env/run_glibc.sh
```

---

## 3. NPU 通路访问联调验证

编写基础的 NPU 单元测试程序 `rknn_create_mem_demo.cpp`，利用 PC 端的 GCC 交叉编译链进行编译，强制链接此 glibc 微环境：

```bash
aarch64-linux-gnu-g++ src/rknn_create_mem_demo.cpp \
  -I ./glibc_libs \
  -L ./glibc_libs \
  -lrknnrt -lpthread -O2 \
  -o rknn_create_mem_demo
```

将编译产物和测试图片发送至板端运行：
```bash
# 执行推理验证
/data/rknn_env/run_glibc.sh ./rknn_create_mem_demo mobilenet_v1.rknn dog_224x224.jpg
```
若控制台成功输出 `Top-5 预测置信度`，则表明 Glibc 旁路加载机制部署正常，NPU 硬件加速通路已对应用层公开。
```

---