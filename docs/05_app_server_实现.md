# 第五部分：应用层开发与系统集成 (ArkTS Client + C++ Daemon)

本系统采用 Client-Server 异构框架，实现 OpenHarmony ArkTS 前端界面与 C++ 底层 NPU 推理服务之间的数据传输与长寿命周期驻留。

---
## 1.交叉编译

进入工作目录执行交叉编译
```base
# 环境变量
GCC_PATH=~/AI_Workspace/toolchain_dir/bin/aarch64-linux-gnu-g++
GLIBC_LIBS_PATH=~/AI_Workspace/glibc_libs

# 编译指令 (务必带上 -O3)
$GCC_PATH face_server_v3.cpp \
  -O3 \
  -I$GLIBC_LIBS_PATH \
  -I../include \
  -L$GLIBC_LIBS_PATH \
  -lrknnrt \
  -lpthread \
  -o face_server
```
---

## 2. C++ 服务端开机守护进程化 (Daemonization)

修改启动配置文件 `device/board/hihope/rk3568/cfg/init.rk3568.cfg`，将 C++ 推理引擎注册到 OpenHarmony 的系统启动流程。开启高可用异常自动拉起（Keep-Alive）：

```json
{
    "name" : "face_server_daemon",
    "path" : ["/system/bin/sh", "-c", "sleep 12; cd /data/rknn_env && ./run_glibc.sh ./face_server"],
    "once" : 0, // 设置为0，若进程崩溃，init进程会在毫秒级内自动将其重新拉起
    "uid" : "root",
    "gid" : ["root", "system"],
    "secon" : "u:r:su:s0" // 赋予高优先级安全上下文，保障NPU节点访问权限
}
```

---

## 3. 跨进程长寿命周期双向二进制通信协议

为了满足图像等大块数据在两个异构进程间的高速传输，设计了私有 TCP 二进制协议格式：
```text
┌─────────────────────────┬───────────────────────────────────┐
│  Length Header (4 Byte) │       Raw JPEG Payload Data       │
│  Big-Endian Integer     │       Binary JPEG Stream          │
└─────────────────────────┴───────────────────────────────────┘
```

### 3.1 ArkTS 端发送封包 (大小端转换)
由于 OpenHarmony 内部为小端序（Little-Endian），而 C++ Socket 接收端通常使用大端序（Big-Endian），因此在发送前需要进行字节位移重组：
```typescript
function buildPacket(jpegBuffer: ArrayBuffer): ArrayBuffer {
  let length = jpegBuffer.byteLength;
  let packet = new ArrayBuffer(4 + length);
  let view = new DataView(packet);
  
  // 转换成标准大端序（网络字节序）长度头
  view.setUint32(0, length, false); 
  
  let targetArray = new Uint8Array(packet, 4);
  let sourceArray = new Uint8Array(jpegBuffer);
  targetArray.set(sourceArray);
  return packet;
}
```

---

## 4. ArkTS 客户端核心优化实践

### 4.1 覆盖图层法消除 XComponent 频繁销毁崩溃
* **Bug 现象**：在相机流与测试图片比对模式之间高频切换时，前端应用频繁闪退。
* **原因分析**：最初采用 `if/else` 的条件渲染。每次切换模式都会导致 `XComponent` 销毁并断开底层的相机通路。由于摄像头启停存在硬件延迟，极易引发竞态崩溃（Race Condition）。
* **解决方案**：重构 UI，使用 `Stack` 布局将 `XComponent` 放置在底层并保持长连接、常驻内存。图片预览和加载组件作为遮罩（Mask）层叠在上部，仅利用透明度或 visibility 进行隐藏与控制。

### 4.2 解决“don't have internal slot”内存泄漏与竞争
* **Bug 现象**：通过相册选择大图发送至 Socket 时，APP 提示 `don't have internal slot`。
* **原因分析**：PhotoViewPicker 返回的图片属于系统跨进程公共资源，返回的 `ArrayBuffer` 异步调用期间由于闭包生命周期不完整，导致对应底层 C++ 原生对象被自动标记释放。
* **解决方案**：引入全局 Socket 对象锁定状态机制（`isActive`）。凡是选取的图片均优先执行 APP 私有沙箱的拷贝与固化，确保图片内存数据对本地连接不释放，从而平息了高吞吐发送时的 Slot 崩溃问题。

---
