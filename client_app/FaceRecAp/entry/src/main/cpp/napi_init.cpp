#define _GNU_SOURCE
#include "napi/native_api.h"
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/mman.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#include <arpa/inet.h>
#include <sys/syscall.h>
#include <errno.h> 
#include <stdio.h> 

// UDS Socket 路径（与服务器保持一致）
#define SOCKET_PATH "/data/storage/el2/base/files/face_server.sock"

// 核心 NAPI 函数：发送图像帧并获取识别结果
static napi_value SendFrameSync(napi_env env, napi_callback_info info) {
    size_t argc = 1;
    napi_value args[1];
    napi_get_cb_info(env, info, &argc, args, nullptr, nullptr);

    // 1. 获取 ArkTS 传过来的 ArrayBuffer 数据和长度
    void* buffer_data = nullptr;
    size_t buffer_length = 0;
    napi_status status = napi_get_arraybuffer_info(env, args[0], &buffer_data, &buffer_length);
    if (status != napi_ok || buffer_data == nullptr || buffer_length == 0) {
        napi_throw_error(env, nullptr, "Invalid ArrayBuffer");
        return nullptr;
    }

    // 2. 创建匿名共享内存文件 (memfd)
    // 如果编译提示找不到 memfd_create，可以使用 syscall(SYS_memfd_create, "npu_frame", MFD_CLOEXEC)
    int shm_fd = open("/data/storage/el2/base/files/temp_frame.jpg", O_RDWR | O_CREAT | O_TRUNC, 0666);
    if (shm_fd < 0) {
        char err_msg[256];
        snprintf(err_msg, sizeof(err_msg), "创建临时文件失败: %s (错误码: %d)", strerror(errno), errno);
        napi_throw_error(env, nullptr, err_msg);
        return nullptr;
    }

    // 将数据写入临时文件并重置指针
    write(shm_fd, buffer_data, buffer_length);
    lseek(shm_fd, 0, SEEK_SET); // 重置文件指针

    // 3. 连接到 face_server 的 Unix Domain Socket
    int sock = socket(AF_UNIX, SOCK_STREAM, 0);
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, SOCKET_PATH, sizeof(addr.sun_path) - 1);

    if (connect(sock, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        char err_msg[256];
        snprintf(err_msg, sizeof(err_msg), "连接失败: %s (错误码: %d)", strerror(errno), errno);
        
        close(shm_fd);
        close(sock);
        napi_throw_error(env, nullptr, err_msg); 
        return nullptr;
    }

    // 4. 组装 SCM_RIGHTS 消息，发送 FD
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
    *(int*)CMSG_DATA(cmsg) = shm_fd; // 把共享内存的 FD 塞进控制消息

    msg.msg_iov = &io;
    msg.msg_iovlen = 1;

    // 发送
    if (sendmsg(sock, &msg, 0) < 0) {
        close(shm_fd);
        close(sock);
        napi_throw_error(env, nullptr, "Failed to send FD via sendmsg");
        return nullptr;
    }

    // 5. 等待接收人脸识别服务器返回的 JSON 结果
    char result_buf[512] = {0};
    int bytes_recv = recv(sock, result_buf, sizeof(result_buf) - 1, 0);

    // 6. 清理资源 (非常重要，防止内存泄漏)
    close(sock);
    close(shm_fd);

    // 7. 将 C++ 字符串转换为 ArkTS 字符串并返回
    napi_value js_result;
    if (bytes_recv > 0) {
        napi_create_string_utf8(env, result_buf, NAPI_AUTO_LENGTH, &js_result);
    } else {
        napi_create_string_utf8(env, "{\"status\":\"error\", \"msg\":\"Server disconnected\"}", NAPI_AUTO_LENGTH, &js_result);
    }

    return js_result;
}

// 模块初始化注册
EXTERN_C_START
static napi_value Init(napi_env env, napi_value exports) {
    napi_property_descriptor desc[] = {
        { "sendFrameSync", nullptr, SendFrameSync, nullptr, nullptr, nullptr, napi_default, nullptr }
    };
    napi_define_properties(env, exports, sizeof(desc) / sizeof(desc[0]), desc);
    return exports;
}
EXTERN_C_END

static napi_module ipcBridgeModule = {
    .nm_version = 1,
    .nm_flags = 0,
    .nm_filename = nullptr,
    .nm_register_func = Init,
    .nm_modname = "ipcbridge", // 模块名
    .nm_priv = ((void*)0),
    .reserved = { 0 },
};

extern "C" __attribute__((constructor)) void RegisterIPCBridgeModule(void) {
    napi_module_register(&ipcBridgeModule);
}