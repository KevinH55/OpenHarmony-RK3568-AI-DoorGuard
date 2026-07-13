# 第五部分：应用层开发与系统集成 (ArkTS Client + C++ Daemon)

本系统采用 C/S 侧车（Sidecar）进程隔离框架，实现 OpenHarmony ArkTS 前端界面与 C++ 底层 NPU 推理服务之间的高速零拷贝数据共享。

---

## 1. 交叉编译与 NAPI 架构合并

由于项目去除了独立的 C++ 模块，将 NAPI 桥接层直接合并入主模块 `entry` 内部。

### 1.1 C++ 推理服务端交叉编译 (PC端)
服务端的 C++ 源码仍需要使用 Glibc 交叉编译器在 PC 上进行编译：
```bash
# 环境变量
GCC_PATH=~/AI_Workspace/toolchain_dir/bin/aarch64-linux-gnu-g++
GLIBC_LIBS_PATH=~/AI_Workspace/glibc_libs

# 编译指令 (务必带上 -O2/O3 进行编译调优)
$GCC_PATH face_server_v3.cpp \
  -O2 \
  -I$GLIBC_LIBS_PATH \
  -I../include \
  -L$GLIBC_LIBS_PATH \
  -lrknnrt \
  -lpthread \
  -o face_server_v3
```

### 1.2 鸿蒙应用端双架构编译配置 (`build-profile.json5`)
为了让 NAPI 编译出的 `libipcbridge.so` 能在不同板子（32位与64位镜像）上顺畅加载，在 `entry/build-profile.json5` 的 `externalNativeOptions` 中配置双架构 ABI 过滤器：
```json5
"externalNativeOptions": {
  "path": "./src/main/cpp/CMakeLists.txt",
  "abiFilters": [
    "armeabi-v7a",
    "arm64-v8a"
  ]
}
```

---

## 2. C++ 服务端开机守护进程化 (Daemonization)

修改启动配置文件 `device/board/hihope/rk3568/cfg/init.rk3568.cfg`，将 C++ 推理引擎注册到 OpenHarmony 的系统启动流程。开启高可用异常自动拉起（Keep-Alive）：

```json
{
    "name" : "face_server_daemon",
    "path" : ["/system/bin/sh", "-c", "sleep 12; cd /data/rknn_env && ./run_glibc.sh ./face_server_v3"],
    "once" : 0, // 设置为0，若进程崩溃，init进程会在毫秒级内自动将其重新拉起
    "uid" : "root",
    "gid" : ["root", "system"],
    "secon" : "u:r:su:s0" // 赋予高优先级安全上下文，保障NPU节点访问权限
}
```

---

## 3. 基于内核句柄传递与共享内存的本地零拷贝通信协议 (UDS + SCM_RIGHTS)

为了避免将 1080p 级别的图像数据通过 Socket 套接字进行昂贵的双重内存拷贝，系统采用 **控制平面** 与 **数据平面** 分离的设计：
*   **控制平面（UDS）**：仅用于握手、发送 4 字节的数据大小，以及跨进程传递“内存钥匙”（File Descriptor）。
*   **数据平面（mmap）**：利用底层的共享内存临时文件，实现物理内存的零拷贝直接读取。

### 3.1 NAPI 桥接层创建临时文件并发送句柄 (`napi_init.cpp`)
在 NAPI（Musl 进程）中，当收到 ArkTS 的 `ArrayBuffer` 图片流后，直接在应用拥有读写权限的私有沙箱目录下建立临时文件，并利用 `sendmsg` 和 `SCM_RIGHTS` 把其文件描述符（FD）作为辅助数据安全地传递给外部进程：
```cpp
// 1. 创建共享临时文件
int shm_fd = open("/data/storage/el2/base/files/temp_frame.jpg", O_RDWR | O_CREAT | O_TRUNC, 0666);

// 2. 将 ArkTS 字节流直接写入该物理内存缓存页中
write(shm_fd, buffer_data, buffer_length);
lseek(shm_fd, 0, SEEK_SET); // 重置文件指针

// 3. 构建信封，将 FD 塞入 msghdr 辅助控制数据区 (SCM_RIGHTS)
struct msghdr msg = {0};
uint32_t net_size = htonl(buffer_length);
struct iovec io = { .iov_base = &net_size, .iov_len = sizeof(net_size) };

char control[CMSG_SPACE(sizeof(int))];
msg.msg_control = control;
msg.msg_controllen = sizeof(control);

struct cmsghdr *cmsg = CMSG_FIRSTHDR(&msg);
cmsg->cmsg_level = SOL_SOCKET;
cmsg->cmsg_type = SCM_RIGHTS;
cmsg->cmsg_len = CMSG_LEN(sizeof(int));
*(int*)CMSG_DATA(cmsg) = shm_fd; // 放入本地 FD

msg.msg_iov = &io;
msg.msg_iovlen = 1;

// 4. 发送控制信标
sendmsg(sock, &msg, 0);
```

### 3.2 守护服务接收句柄并执行直接映射 (`face_server_v3.cpp`)
守护进程通过 `recvmsg` 获得属于其文件描述符表的新 FD 拷贝后，直接调用 `mmap` 进行内存映射：
```cpp
// 1. 从控制信头解析出内核安全克隆的本地 FD
int shm_fd = receive_fd(client_fd, &img_size);

// 2. 通过 mmap 让服务端的虚拟地址空间直接指向这块物理内存页 (Zero-Copy)
unsigned char* mmap_ptr = (unsigned char*)mmap(NULL, img_size, PROT_READ, MAP_SHARED, shm_fd, 0);

// 3. stb_image 零拷贝直接解码读取
unsigned char* img = stbi_load_from_memory(mmap_ptr, img_size, &w, &h, &c, 3);
```

---

## 4. ArkTS 客户端核心优化实践

### 4.1 覆盖图层法消除 XComponent 频繁销毁崩溃
* **Bug 现象**：在相机流与测试图片比对模式之间高频切换时，前端应用频繁闪退。
* **原因分析**：最初采用 `if/else` 的条件渲染。每次切换模式都会导致 `XComponent` 销毁并断开底层的相机通路。由于摄像头启停存在硬件延迟，极易引发竞态崩溃（Race Condition）。
* **解决方案**：重构 UI，使用 `Stack` 布局将 `XComponent` 放置在底层并保持长连接、常驻内存。图片预览和加载组件作为遮罩（Mask）层叠在上部，仅利用透明度或 visibility 进行隐藏与控制。

### 4.2 解决“don't have internal slot”内存泄漏与竞争
* **Bug 现象**：通过相册选择大图发送时，APP 提示 `don't have internal slot`。
* **原因分析**：PhotoViewPicker 返回的图片属于系统跨进程公共资源，返回的 `ArrayBuffer` 异步调用期间由于闭包生命周期不完整，导致对应底层 C++ 原生对象被自动标记释放。
* **解决方案**：引入全局 Socket 对象锁定状态机制（`isActive`）。凡是选取的图片均优先执行 APP 沙箱的拷贝与固化，确保图片内存数据对本地连接不释放，从而平息了高吞吐发送时的 Slot 崩溃问题。