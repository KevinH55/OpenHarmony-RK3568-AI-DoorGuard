#include <stdio.h>
#include <stdlib.h>
#include "rknn_api.h" // 引用 SDK 里的头文件

int main() {
    printf("Check 1: Start testing...\n");
    
    rknn_context ctx = 0;
    // 尝试初始化 NPU，这是真正触碰硬件的一步
    // 传入 NULL 表示不加载模型，仅测试 NPU 上下文创建
    int ret = rknn_init(&ctx, NULL, 0, 0, NULL);
    
    if (ret < 0) {
        printf("❌ Check 2: rknn_init failed! ret=%d\n", ret);
        // 常见错误码: -1(Fail), -6(Driver mismatch/Ver error)
        return -1;
    }
    
    printf("✅ Check 2: rknn_init success! NPU is alive.\n");
    
    // 查询 SDK 版本
    rknn_sdk_version version;
    ret = rknn_query(ctx, RKNN_QUERY_SDK_VERSION, &version, sizeof(rknn_sdk_version));
    if (ret == 0) {
        printf("ℹ️  SDK Version: %s, Driver Version: %s\n", version.api_version, version.drv_version);
    }

    rknn_destroy(ctx);
    return 0;
}
